from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier, XGBRegressor

from analytics.pipeline import (
    DAILY_MODEL_COLUMNS,
    LOCATION_KEYS,
    TARGET_COLUMNS,
    TEST_END_DATE,
    TEST_START_DATE,
    TRAIN_END_DATE,
    TRAIN_START_DATE,
    VALIDATION_END_DATE,
    VALIDATION_START_DATE,
    add_volatility_score,
    build_supervised_data,
    load_daily_data,
    temporal_split,
)
from analytics.report import generate_report


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILES = [
    ROOT / "data" / "2015_2025" / "historical_2015_2025.parquet",
    ROOT / "data" / "2026_present" / "historical_2026_present.parquet",
]
RESULTS_DIR = ROOT / "analytics" / "results"
RANDOM_SEED = 42
LSTM_SEQUENCE_DAYS = 7
LSTM_EPOCHS = 10
LSTM_EARLY_STOPPING_PATIENCE = 2
CLASS_NAMES = ["low", "medium", "high"]
N_JOBS = max(1, min(8, os.cpu_count() or 1))


class MultiOutputLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_size, len(TARGET_COLUMNS))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(values)
        return self.output(sequence_output[:, -1, :])


def set_random_seeds() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.set_num_threads(N_JOBS)


def split_samples(
    samples: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    train_mask, validation_mask, test_mask = temporal_split(
        samples["target_date"]
    )
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError(
            "Train (2020-2024), validation (2025), and test (2026) "
            "rows are all required."
        )
    return train_mask, validation_mask, test_mask


def calculate_regression_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    model_name: str,
    split_name: str,
) -> list[dict[str, Any]]:
    mae = mean_absolute_error(actual, predicted, multioutput="raw_values")
    rmse = np.sqrt(
        mean_squared_error(actual, predicted, multioutput="raw_values")
    )
    r2 = r2_score(actual, predicted, multioutput="raw_values")
    return [
        {
            "model": model_name,
            "split": split_name,
            "target": target,
            "mae": float(mae[index]),
            "rmse": float(rmse[index]),
            "r2": float(r2[index]),
        }
        for index, target in enumerate(TARGET_COLUMNS)
    ]


def build_lstm_sequences(
    daily: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    sequences: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    metadata: list[pd.DataFrame] = []

    for (province, district), location in daily.groupby(
        LOCATION_KEYS, observed=True, sort=False
    ):
        location = location.sort_values("date")
        daily_values = location[DAILY_MODEL_COLUMNS].to_numpy(
            dtype=np.float32
        )
        target_values = location[
            list(TARGET_COLUMNS.values())
        ].to_numpy(dtype=np.float32)
        if len(location) <= LSTM_SEQUENCE_DAYS:
            continue

        windows = np.lib.stride_tricks.sliding_window_view(
            daily_values,
            window_shape=LSTM_SEQUENCE_DAYS,
            axis=0,
        )
        windows = np.moveaxis(windows, -1, 1)[:-1]
        sequences.append(windows)
        targets.append(target_values[LSTM_SEQUENCE_DAYS:])
        metadata.append(
            pd.DataFrame(
                {
                    "province": province,
                    "district": district,
                    "target_date": location["date"].iloc[
                        LSTM_SEQUENCE_DAYS:
                    ].to_numpy(),
                    "target_volatility_score": location[
                        "volatility_score"
                    ].iloc[LSTM_SEQUENCE_DAYS:].to_numpy(),
                }
            )
        )

    if not sequences:
        raise ValueError("Not enough daily history to create LSTM sequences.")
    all_sequences = np.concatenate(sequences, axis=0)
    all_targets = np.concatenate(targets, axis=0)
    all_metadata = pd.concat(metadata, ignore_index=True)
    chronological_order = np.argsort(
        pd.to_datetime(all_metadata["target_date"]).to_numpy(),
        kind="stable",
    )
    return (
        all_sequences[chronological_order],
        all_targets[chronological_order],
        all_metadata.iloc[chronological_order].reset_index(drop=True),
    )


def train_lstm(
    sequences: np.ndarray,
    targets: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    test_mask: np.ndarray,
) -> tuple[dict[str, np.ndarray], int]:
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    x_train = sequences[train_mask]
    y_train = targets[train_mask]

    x_scaler.fit(x_train.reshape(-1, x_train.shape[-1]))
    x_train = x_scaler.transform(
        x_train.reshape(-1, x_train.shape[-1])
    ).reshape(x_train.shape)
    x_validation = sequences[validation_mask]
    x_validation = x_scaler.transform(
        x_validation.reshape(-1, x_validation.shape[-1])
    ).reshape(x_validation.shape)
    x_test = sequences[test_mask]
    x_test = x_scaler.transform(
        x_test.reshape(-1, x_test.shape[-1])
    ).reshape(x_test.shape)
    y_scaler.fit(y_train)
    y_train = y_scaler.transform(y_train).astype(np.float32)
    y_validation = y_scaler.transform(
        targets[validation_mask]
    ).astype(np.float32)

    train_dataset = TensorDataset(
        torch.from_numpy(x_train.astype(np.float32, copy=False)),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )
    validation_dataset = TensorDataset(
        torch.from_numpy(x_validation.astype(np.float32, copy=False)),
        torch.from_numpy(y_validation),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1024,
        shuffle=False,
        num_workers=0,
    )
    model = MultiOutputLSTM(input_size=sequences.shape[-1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.MSELoss()
    best_validation_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(LSTM_EPOCHS):
        model.train()
        for batch_values, batch_targets in train_loader:
            optimizer.zero_grad()
            predictions = model(batch_values)
            loss = loss_function(predictions, batch_targets)
            loss.backward()
            optimizer.step()
        model.eval()
        validation_loss_total = 0.0
        validation_count = 0
        with torch.no_grad():
            for batch_values, batch_targets in validation_loader:
                predictions = model(batch_values)
                loss = loss_function(predictions, batch_targets)
                validation_loss_total += float(loss.item()) * len(batch_values)
                validation_count += len(batch_values)
        validation_loss = validation_loss_total / validation_count
        print(
            f"LSTM epoch {epoch + 1}/{LSTM_EPOCHS}: "
            f"validation MSE={validation_loss:.5f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= LSTM_EARLY_STOPPING_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("LSTM training did not produce a validation model.")
    model.load_state_dict(best_state)

    model.eval()
    predictions: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for split_name, values in (
            ("validation", x_validation),
            ("test", x_test),
        ):
            split_predictions = []
            for start in range(0, len(values), 1024):
                batch = torch.from_numpy(
                    values[start : start + 1024].astype(
                        np.float32,
                        copy=False,
                    )
                )
                split_predictions.append(model(batch).numpy())
            predictions[split_name] = y_scaler.inverse_transform(
                np.concatenate(split_predictions, axis=0)
            )
    return predictions, best_epoch


def train_regression_models(
    samples: pd.DataFrame,
    feature_columns: list[str],
    train_mask: pd.Series,
    validation_mask: pd.Series,
    test_mask: pd.Series,
    daily: pd.DataFrame,
) -> tuple[list[dict[str, Any]], pd.DataFrame, int]:
    sequence_values, sequence_targets, sequence_metadata = build_lstm_sequences(
        daily
    )
    sequence_train_mask, sequence_validation_mask, sequence_test_mask = (
        temporal_split(sequence_metadata["target_date"])
    )
    sequence_train_mask = sequence_train_mask.to_numpy()
    sequence_validation_mask = sequence_validation_mask.to_numpy()
    sequence_test_mask = sequence_test_mask.to_numpy()
    print("Training regression model: multi_output_lstm")
    lstm_predictions, best_lstm_epoch = train_lstm(
        sequence_values,
        sequence_targets,
        sequence_train_mask,
        sequence_validation_mask,
        sequence_test_mask,
    )
    metric_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    for split_name, split_mask in (
        ("validation", sequence_validation_mask),
        ("test", sequence_test_mask),
    ):
        split_actual = sequence_targets[split_mask]
        split_metadata = sequence_metadata.loc[split_mask].reset_index(
            drop=True
        )
        metric_rows.extend(
            calculate_regression_metrics(
                split_actual,
                lstm_predictions[split_name],
                "multi_output_lstm",
                split_name,
            )
        )
        for target_index, target_name in enumerate(TARGET_COLUMNS):
            prediction_frames.append(
                split_metadata[
                    ["province", "district", "target_date"]
                ].assign(
                    model="multi_output_lstm",
                    split=split_name,
                    target=target_name,
                    actual=split_actual[:, target_index],
                    prediction=lstm_predictions[split_name][:, target_index],
                )
            )
    del sequence_values, sequence_targets, sequence_metadata

    target_columns = [f"target_{name}" for name in TARGET_COLUMNS]
    x_train = samples.loc[train_mask, feature_columns].to_numpy(
        dtype=np.float32
    )
    y_train = samples.loc[train_mask, target_columns].to_numpy(
        dtype=np.float32
    )
    models: dict[str, Any] = {
        "multiple_linear_regression": make_pipeline(
            StandardScaler(),
            LinearRegression(n_jobs=N_JOBS),
        ),
        "lightgbm": MultiOutputRegressor(
            LGBMRegressor(
                n_estimators=180,
                learning_rate=0.05,
                num_leaves=31,
                subsample=1.0,
                subsample_freq=0,
                colsample_bytree=1.0,
                n_jobs=N_JOBS,
                random_state=RANDOM_SEED,
                verbosity=-1,
            ),
            n_jobs=1,
        ),
        "xgboost": MultiOutputRegressor(
            XGBRegressor(
                n_estimators=180,
                max_depth=6,
                learning_rate=0.05,
                subsample=1.0,
                colsample_bytree=1.0,
                objective="reg:squarederror",
                tree_method="hist",
                n_jobs=N_JOBS,
                random_state=RANDOM_SEED,
                verbosity=0,
            ),
            n_jobs=1,
        ),
    }

    split_masks = {
        "validation": validation_mask,
        "test": test_mask,
    }
    for model_name, model in models.items():
        print(f"Training regression model: {model_name}")
        model.fit(x_train, y_train)
        for split_name, split_mask in split_masks.items():
            x_split = samples.loc[split_mask, feature_columns].to_numpy(
                dtype=np.float32
            )
            y_split = samples.loc[split_mask, target_columns].to_numpy(
                dtype=np.float32
            )
            predictions = model.predict(x_split)
            metric_rows.extend(
                calculate_regression_metrics(
                    y_split,
                    predictions,
                    model_name,
                    split_name,
                )
            )
            split_metadata = samples.loc[
                split_mask, ["province", "district", "target_date"]
            ].reset_index(drop=True)
            for target_index, target_name in enumerate(TARGET_COLUMNS):
                prediction_frames.append(
                    split_metadata.assign(
                        model=model_name,
                        split=split_name,
                        target=target_name,
                        actual=y_split[:, target_index],
                        prediction=predictions[:, target_index],
                    )
                )

    return (
        metric_rows,
        pd.concat(prediction_frames, ignore_index=True),
        best_lstm_epoch,
    )


def train_volatility_classifier(
    samples: pd.DataFrame,
    feature_columns: list[str],
    train_mask: pd.Series,
    validation_mask: pd.Series,
    test_mask: pd.Series,
) -> tuple[
    pd.DataFrame,
    dict[str, pd.DataFrame],
    pd.DataFrame,
    dict[str, float],
]:
    train_scores = samples.loc[train_mask, "target_volatility_score"]
    lower_threshold, upper_threshold = np.quantile(
        train_scores, [1 / 3, 2 / 3]
    )
    if lower_threshold >= upper_threshold:
        raise ValueError(
            "Training volatility scores do not support three distinct classes."
        )

    train_labels = np.digitize(
        train_scores.to_numpy(),
        [lower_threshold, upper_threshold],
        right=True,
    )
    classifier = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=1.0,
        colsample_bytree=1.0,
        objective="multi:softprob",
        num_class=len(CLASS_NAMES),
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=N_JOBS,
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    x_train = samples.loc[train_mask, feature_columns].to_numpy(
        dtype=np.float32
    )
    classifier.fit(x_train, train_labels)
    metrics: list[dict[str, Any]] = []
    confusion_matrices: dict[str, pd.DataFrame] = {}
    prediction_frames: list[pd.DataFrame] = []
    for split_name, split_mask in (
        ("validation", validation_mask),
        ("test", test_mask),
    ):
        split_scores = samples.loc[
            split_mask, "target_volatility_score"
        ].to_numpy()
        actual_labels = np.digitize(
            split_scores,
            [lower_threshold, upper_threshold],
            right=True,
        )
        split_features = samples.loc[
            split_mask, feature_columns
        ].to_numpy(dtype=np.float32)
        predictions = classifier.predict(split_features).astype(int)
        metrics.append(
            {
                "model": "xgboost_classifier",
                "split": split_name,
                "accuracy": accuracy_score(actual_labels, predictions),
                "macro_f1": f1_score(
                    actual_labels,
                    predictions,
                    average="macro",
                    zero_division=0,
                ),
                "volatility_low_threshold": float(lower_threshold),
                "volatility_high_threshold": float(upper_threshold),
            }
        )
        matrix = confusion_matrix(
            actual_labels,
            predictions,
            labels=np.arange(len(CLASS_NAMES)),
        )
        confusion_matrices[split_name] = pd.DataFrame(
            matrix,
            index=pd.Index(CLASS_NAMES, name="actual"),
            columns=pd.Index(CLASS_NAMES, name="predicted"),
        )
        split_metadata = samples.loc[
            split_mask, ["province", "district", "target_date"]
        ].reset_index(drop=True)
        prediction_frames.append(
            split_metadata.assign(
                split=split_name,
                actual=[CLASS_NAMES[label] for label in actual_labels],
                prediction=[CLASS_NAMES[label] for label in predictions],
            )
        )
    thresholds = {
        "low_medium": float(lower_threshold),
        "medium_high": float(upper_threshold),
    }
    return (
        pd.DataFrame(metrics),
        confusion_matrices,
        pd.concat(prediction_frames, ignore_index=True),
        thresholds,
    )


def build_anomaly_alerts(
    daily: pd.DataFrame,
) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    feature_columns = [
        "temperature_mean_c",
        "temperature_min_c",
        "temperature_max_c",
        "humidity_mean_pct",
        "wind_mean_10m_ms",
        "wind_max_10m_ms",
        "cloud_mean_pct",
        "solar_irradiation_mj_m2_day",
        "et0_fao56_mm_day",
        "latitude",
        "longitude",
        "elevation",
        "day_of_year_sin",
        "day_of_year_cos",
    ]
    train_mask, _, _ = temporal_split(daily["date"])
    detector = IsolationForest(
        n_estimators=150,
        contamination=0.01,
        random_state=RANDOM_SEED,
        n_jobs=N_JOBS,
    )
    detector.fit(daily.loc[train_mask, feature_columns])

    train_daily = daily.loc[train_mask]
    thresholds = (
        train_daily.groupby(LOCATION_KEYS, observed=True)
        .agg(
            heat_temperature_threshold_c=(
                "temperature_max_c",
                lambda values: values.quantile(0.95),
            ),
            high_wind_threshold_ms=(
                "wind_max_10m_ms",
                lambda values: values.quantile(0.95),
            ),
            high_cloud_threshold_pct=(
                "cloud_mean_pct",
                lambda values: values.quantile(0.95),
            ),
            low_solar_threshold_mj_m2_day=(
                "solar_irradiation_mj_m2_day",
                lambda values: values.quantile(0.05),
            ),
        )
        .reset_index()
    )
    all_days = daily.merge(thresholds, on=LOCATION_KEYS, how="left")
    all_days = all_days.sort_values(
        [*LOCATION_KEYS, "date"], ignore_index=True
    )
    all_days["warm_day"] = (
        all_days["temperature_max_c"]
        >= all_days["heat_temperature_threshold_c"]
    )
    all_days["heatwave_alert"] = all_days.groupby(
        LOCATION_KEYS, observed=True, sort=False
    )["warm_day"].transform(
        lambda values: values.rolling(3, min_periods=3).sum().ge(3)
    )
    split_ranges = {
        "validation": (VALIDATION_START_DATE, VALIDATION_END_DATE),
        "test": (TEST_START_DATE, TEST_END_DATE),
    }
    results: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for split_name, (start_date, end_date) in split_ranges.items():
        split_daily = all_days.loc[
            (all_days["date"] >= start_date)
            & (all_days["date"] < end_date)
        ].copy()
        split_daily["anomaly_score"] = detector.decision_function(
            split_daily[feature_columns]
        )
        split_daily["isolation_forest_anomaly"] = (
            detector.predict(split_daily[feature_columns]) == -1
        )
        split_daily["storm_like_proxy"] = split_daily[
            "isolation_forest_anomaly"
        ] & (
            (
                split_daily["wind_max_10m_ms"]
                >= split_daily["high_wind_threshold_ms"]
            )
            | (
                (
                    split_daily["cloud_mean_pct"]
                    >= split_daily["high_cloud_threshold_pct"]
                )
                & (
                    split_daily["solar_irradiation_mj_m2_day"]
                    <= split_daily["low_solar_threshold_mj_m2_day"]
                )
            )
        )
        split_daily["alert_type"] = np.select(
            [
                split_daily["heatwave_alert"],
                split_daily["storm_like_proxy"],
                split_daily["isolation_forest_anomaly"],
            ],
            ["heatwave", "storm_like_proxy", "other_anomaly"],
            default="none",
        )
        alert_rows = split_daily.loc[
            split_daily["alert_type"] != "none",
            [
                *LOCATION_KEYS,
                "date",
                "alert_type",
                "anomaly_score",
                "temperature_max_c",
                "wind_max_10m_ms",
                "cloud_mean_pct",
                "solar_irradiation_mj_m2_day",
            ],
        ].reset_index(drop=True)
        score_rows = split_daily[
            [
                *LOCATION_KEYS,
                "date",
                "anomaly_score",
                "isolation_forest_anomaly",
            ]
        ].reset_index(drop=True)
        results[split_name] = (alert_rows, score_rows)
    return results


def main() -> None:
    set_random_seeds()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 2020-2026 weather parquet files.")
    daily = add_volatility_score(load_daily_data(INPUT_FILES))
    samples, feature_columns = build_supervised_data(daily)
    train_mask, validation_mask, test_mask = split_samples(samples)
    print(
        f"Prepared {len(daily):,} complete district-days and "
        f"{len(samples):,} next-day samples; "
        f"train={int(train_mask.sum()):,}, "
        f"validation={int(validation_mask.sum()):,}, "
        f"test={int(test_mask.sum()):,}."
    )

    regression_metrics, regression_predictions, best_lstm_epoch = train_regression_models(
        samples,
        feature_columns,
        train_mask,
        validation_mask,
        test_mask,
        daily,
    )
    regression_metrics_frame = pd.DataFrame(regression_metrics)
    regression_metrics_frame.to_csv(
        RESULTS_DIR / "regression_metrics.csv", index=False
    )
    for split_name, suffix in (
        ("validation", "2025_validation"),
        ("test", "2026_test"),
    ):
        regression_predictions.loc[
            regression_predictions["split"] == split_name
        ].to_csv(
            RESULTS_DIR / f"regression_predictions_{suffix}.csv",
            index=False,
        )
    validation_best = (
        regression_metrics_frame.loc[
            regression_metrics_frame["split"] == "validation"
        ]
        .sort_values("rmse")
        .drop_duplicates("target")
    )
    test_metrics_for_selected = regression_metrics_frame.loc[
        (regression_metrics_frame["split"] == "test")
        & regression_metrics_frame["target"].isin(
            validation_best["target"]
        )
    ]
    selected_models = validation_best.merge(
        test_metrics_for_selected,
        on=["target", "model"],
        suffixes=("_validation", "_test"),
    )
    selected_models.to_csv(
        RESULTS_DIR / "best_models_selected_by_validation.csv",
        index=False,
    )

    (
        classification_metrics,
        confusion_matrices,
        class_predictions,
        volatility_thresholds,
    ) = (
        train_volatility_classifier(
            samples,
            feature_columns,
            train_mask,
            validation_mask,
            test_mask,
        )
    )
    classification_metrics.to_csv(
        RESULTS_DIR / "classification_metrics.csv", index=False
    )
    for split_name, suffix in (
        ("validation", "2025_validation"),
        ("test", "2026_test"),
    ):
        confusion_matrices[split_name].to_csv(
            RESULTS_DIR / f"volatility_confusion_matrix_{suffix}.csv"
        )
        class_predictions.loc[
            class_predictions["split"] == split_name
        ].to_csv(
            RESULTS_DIR / f"volatility_predictions_{suffix}.csv",
            index=False,
        )

    anomaly_outputs = build_anomaly_alerts(daily)
    for split_name, suffix in (
        ("validation", "2025_validation"),
        ("test", "2026_test"),
    ):
        alerts, anomaly_scores = anomaly_outputs[split_name]
        alerts.to_csv(
            RESULTS_DIR / f"anomaly_alerts_{suffix}.csv",
            index=False,
        )
        anomaly_scores.to_csv(
            RESULTS_DIR / f"anomaly_scores_{suffix}.csv",
            index=False,
        )

    summary = {
        "input_files": [
            str(path.relative_to(ROOT)) for path in INPUT_FILES
        ],
        "data_year_range": [
            TRAIN_START_DATE.year,
            TEST_END_DATE.year - 1,
        ],
        "training_target_year_range": [
            TRAIN_START_DATE.year,
            TRAIN_END_DATE.year - 1,
        ],
        "validation_target_year": VALIDATION_START_DATE.year,
        "test_target_year": TEST_START_DATE.year,
        "test_data_through": daily["date"].max().date().isoformat(),
        "complete_district_days": len(daily),
        "training_samples": int(train_mask.sum()),
        "validation_samples": int(validation_mask.sum()),
        "test_samples": int(test_mask.sum()),
        "regression_targets": list(TARGET_COLUMNS),
        "volatility_class_thresholds": volatility_thresholds,
        "random_seed": RANDOM_SEED,
        "lstm_sequence_days": LSTM_SEQUENCE_DAYS,
        "lstm_max_epochs": LSTM_EPOCHS,
        "lstm_best_validation_epoch": best_lstm_epoch,
        "selected_regression_models": {
            str(row.target): str(row.model)
            for row in selected_models.itertuples()
        },
        "weather_anomaly_alert_rows": {
            split_name: len(anomaly_outputs[split_name][0])
            for split_name in anomaly_outputs
        },
    }
    with (RESULTS_DIR / "run_summary.json").open(
        "w", encoding="utf-8"
    ) as summary_file:
        json.dump(summary, summary_file, indent=2)

    print("\nRegression metrics (validation and test):")
    print(regression_metrics_frame.to_string(index=False))
    print("\nModels selected by 2025 validation RMSE:")
    print(selected_models.to_string(index=False))
    print("\nVolatility classification metrics:")
    print(classification_metrics.to_string(index=False))
    report_path = generate_report(RESULTS_DIR)
    print("\nSaved machine-readable results to analytics/results/.")
    print(f"Human-readable report: analytics/reports/{report_path.name}")


if __name__ == "__main__":
    main()
