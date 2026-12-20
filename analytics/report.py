from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "Tahoma"


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "analytics" / "results"
DEFAULT_REPORTS_DIR = ROOT / "analytics" / "reports"
MODEL_LABELS = {
    "multiple_linear_regression": "Linear Regression",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "multi_output_lstm": "Multi-Output LSTM",
}
TARGET_LABELS = {
    "solar_irradiation_mj_m2_day": "รังสีคลื่นสั้นรายวัน (MJ/m²/วัน)",
    "temperature_mean_c": "อุณหภูมิเฉลี่ยรายวัน (°C)",
    "et0_fao56_mm_day": "ET0 ตาม FAO-56 (mm/วัน)",
}
SPLIT_LABELS = {
    "validation": "ตรวจสอบ (ปี 2025)",
    "test": "ทดสอบ (ปี 2026)",
}
SPLIT_SUFFIXES = {
    "validation": "2025_validation",
    "test": "2026_test",
}
TARGET_ORDER = list(TARGET_LABELS)
PREDICTION_COLUMNS = [
    "province",
    "district",
    "target_date",
    "model",
    "split",
    "target",
    "actual",
    "prediction",
]


def _plot_regression_metrics(
    metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    metric_labels = [
        ("mae", "MAE (ยิ่งต่ำยิ่งดี)"),
        ("rmse", "RMSE (ยิ่งต่ำยิ่งดี)"),
        ("r2", "R² (ยิ่งใกล้ 1 ยิ่งดี)"),
    ]
    model_names = [
        model for model in MODEL_LABELS if model in metrics["model"].unique()
    ]
    figure, axes = plt.subplots(3, 3, figsize=(18, 12))
    colors = {"validation": "#3973ac", "test": "#e07a36"}
    x_positions = np.arange(len(model_names))
    bar_width = 0.36

    for row_index, (target, target_label) in enumerate(TARGET_LABELS.items()):
        target_metrics = metrics.loc[metrics["target"] == target]
        for column_index, (metric, metric_label) in enumerate(metric_labels):
            axis = axes[row_index, column_index]
            for split_index, split_name in enumerate(SPLIT_LABELS):
                split_values = (
                    target_metrics.loc[
                        target_metrics["split"] == split_name
                    ]
                    .set_index("model")[metric]
                    .reindex(model_names)
                )
                offset = (split_index - 0.5) * bar_width
                axis.bar(
                    x_positions + offset,
                    split_values,
                    width=bar_width,
                    color=colors[split_name],
                    label=SPLIT_LABELS[split_name],
                )
            if metric == "r2":
                axis.axhline(0, color="#555555", linewidth=0.8)
            axis.set_title(f"{target_label}\n{metric_label}")
            axis.set_xticks(x_positions)
            axis.set_xticklabels(
                [MODEL_LABELS[name] for name in model_names],
                rotation=20,
                ha="right",
            )
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_confusion_matrix(
    matrix: pd.DataFrame,
    split_name: str,
    output_path: Path,
) -> None:
    class_labels = {
        "low": "ต่ำ",
        "medium": "ปานกลาง",
        "high": "สูง",
    }
    matrix = matrix.rename(
        index=class_labels,
        columns=class_labels,
    )
    values = matrix.to_numpy()
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(values, cmap="Blues")
    figure.colorbar(image, ax=axis, label="จำนวนตัวอย่าง")
    axis.set_xticks(np.arange(len(matrix.columns)))
    axis.set_yticks(np.arange(len(matrix.index)))
    axis.set_xticklabels(matrix.columns)
    axis.set_yticklabels(matrix.index)
    axis.set_xlabel("โมเดลทำนาย")
    axis.set_ylabel("ระดับจริง")
    axis.set_title(f"Confusion Matrix: {SPLIT_LABELS[split_name]}")
    midpoint = values.max() / 2 if values.size else 0
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            axis.text(
                column_index,
                row_index,
                f"{values[row_index, column_index]:,}",
                ha="center",
                va="center",
                color="white"
                if values[row_index, column_index] > midpoint
                else "black",
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_classification_metrics(
    metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    metric_columns = ["accuracy", "macro_f1"]
    split_names = list(SPLIT_LABELS)
    positions = np.arange(len(split_names))
    bar_width = 0.32
    figure, axis = plt.subplots(figsize=(8, 5))
    for index, metric in enumerate(metric_columns):
        values = (
            metrics.set_index("split")[metric]
            .reindex(split_names)
            .to_numpy()
        )
        axis.bar(
            positions + (index - 0.5) * bar_width,
            values,
            width=bar_width,
            label=metric.replace("_", " ").title(),
        )
    axis.set_xticks(positions)
    axis.set_xticklabels([SPLIT_LABELS[name] for name in split_names])
    axis.set_ylim(0, 1)
    axis.set_ylabel("คะแนน (0-1)")
    axis.set_title("การจำแนกระดับความผันผวนวันถัดไป")
    axis.legend(["Accuracy", "Macro F1"])
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_alert_counts(
    results_dir: Path,
    output_path: Path,
) -> pd.DataFrame:
    alert_types = ["heatwave", "storm_like_proxy", "other_anomaly"]
    alert_labels = {
        "heatwave": "คลื่นความร้อน",
        "storm_like_proxy": "อากาศคล้ายพายุ (proxy)",
        "other_anomaly": "ความผิดปกติอื่น",
    }
    rows = []
    for split_name, suffix in SPLIT_SUFFIXES.items():
        path = results_dir / f"anomaly_alerts_{suffix}.csv"
        alerts = pd.read_csv(path)
        counts = alerts["alert_type"].value_counts()
        rows.append(
            {
                "split": SPLIT_LABELS[split_name],
                **{alert_type: int(counts.get(alert_type, 0)) for alert_type in alert_types},
            }
        )
    counts_frame = pd.DataFrame(rows)
    figure, axis = plt.subplots(figsize=(9, 5))
    counts_frame.set_index("split")[alert_types].plot(
        kind="bar",
        ax=axis,
        color=["#d95f59", "#4472a1", "#8c8c8c"],
    )
    axis.set_ylabel("จำนวนรายการแจ้งเตือน")
    axis.set_title("จำนวนรายการแจ้งเตือนในแต่ละช่วง")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(
        [alert_labels[label] for label in alert_types],
        title="ประเภท",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return counts_frame


def _read_selected_predictions(
    results_dir: Path,
    selected_models: pd.DataFrame,
) -> pd.DataFrame:
    models_by_target = selected_models.set_index("target")["model"].to_dict()
    prediction_frames = []
    for split_name, suffix in SPLIT_SUFFIXES.items():
        predictions = pd.read_csv(
            results_dir / f"regression_predictions_{suffix}.csv",
            usecols=PREDICTION_COLUMNS,
        )
        predictions = predictions.loc[
            predictions["model"].eq(predictions["target"].map(models_by_target))
        ].copy()
        predictions["target_date"] = pd.to_datetime(
            predictions["target_date"],
            errors="raise",
        )
        predictions["split"] = split_name
        prediction_frames.append(predictions)

    selected = pd.concat(prediction_frames, ignore_index=True)
    if selected.duplicated(
        ["province", "district", "target_date", "target"]
    ).any():
        raise ValueError("Selected regression predictions contain duplicates.")
    selected["month"] = selected["target_date"].dt.month
    selected["residual"] = selected["prediction"] - selected["actual"]
    return selected


def _add_persistence_baseline(predictions: pd.DataFrame) -> pd.DataFrame:
    location_target = ["province", "district", "target"]
    previous_actuals = predictions[
        [*location_target, "target_date", "actual"]
    ].copy()
    previous_actuals["target_date"] += pd.Timedelta(days=1)
    previous_actuals = previous_actuals.rename(
        columns={"actual": "persistence_prediction"}
    )
    return predictions.merge(
        previous_actuals,
        on=[*location_target, "target_date"],
        how="left",
        validate="one_to_one",
    )


def _regression_metric_values(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, float | int]:
    actual_values = actual.to_numpy(dtype=float)
    predicted_values = predicted.to_numpy(dtype=float)
    residuals = predicted_values - actual_values
    total_variance = np.square(actual_values - actual_values.mean()).sum()
    r2 = (
        1 - np.square(residuals).sum() / total_variance
        if total_variance > 0
        else float("nan")
    )
    return {
        "n": len(actual_values),
        "mae": float(np.abs(residuals).mean()),
        "rmse": float(np.sqrt(np.square(residuals).mean())),
        "r2": float(r2),
    }


def _grouped_regression_metrics(
    predictions: pd.DataFrame,
    group_columns: list[str],
    prediction_column: str = "prediction",
) -> pd.DataFrame:
    rows = []
    for key, group in predictions.groupby(
        group_columns,
        observed=True,
        dropna=False,
        sort=True,
    ):
        values = key if isinstance(key, tuple) else (key,)
        rows.append(
            {
                **dict(zip(group_columns, values)),
                **_regression_metric_values(
                    group["actual"],
                    group[prediction_column],
                ),
            }
        )
    return pd.DataFrame(rows)


def _baseline_comparison_metrics(
    paired_predictions: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for (split_name, target), group in paired_predictions.groupby(
        ["split", "target"],
        observed=True,
        sort=True,
    ):
        model_name = group["model"].iloc[0]
        for label, prediction_column in (
            (MODEL_LABELS[model_name], "prediction"),
            ("Persistence (ค่าจริงวันก่อนหน้า)", "persistence_prediction"),
        ):
            rows.append(
                {
                    "split": split_name,
                    "target": target,
                    "model": label,
                    **_regression_metric_values(
                        group["actual"],
                        group[prediction_column],
                    ),
                }
            )
    return pd.DataFrame(rows)


def _plot_baseline_comparison(
    metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    baseline_label = "Persistence (ค่าจริงวันก่อนหน้า)"
    width = 0.36
    for axis, split_name in zip(axes, SPLIT_LABELS):
        split_metrics = metrics.loc[metrics["split"] == split_name]
        positions = np.arange(len(TARGET_ORDER))
        selected_rmse = (
            split_metrics.loc[split_metrics["model"] != baseline_label]
            .set_index("target")["rmse"]
            .reindex(TARGET_ORDER)
        )
        baseline_rmse = (
            split_metrics.loc[split_metrics["model"] == baseline_label]
            .set_index("target")["rmse"]
            .reindex(TARGET_ORDER)
        )
        axis.bar(
            positions - width / 2,
            selected_rmse,
            width=width,
            label="โมเดลที่เลือกจาก Validation",
            color="#3973ac",
        )
        axis.bar(
            positions + width / 2,
            baseline_rmse,
            width=width,
            label="Persistence",
            color="#e07a36",
        )
        axis.set_xticks(positions)
        axis.set_xticklabels(
            [TARGET_LABELS[target] for target in TARGET_ORDER],
            rotation=20,
            ha="right",
        )
        axis.set_title(SPLIT_LABELS[split_name])
        axis.set_ylabel("RMSE (ยิ่งต่ำยิ่งดี)")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2)
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_prediction_diagnostics(
    test_predictions: pd.DataFrame,
    actual_prediction_path: Path,
    residual_path: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, target in zip(axes, TARGET_ORDER):
        target_data = test_predictions.loc[
            test_predictions["target"] == target
        ]
        plot_data = target_data.sample(
            n=min(8000, len(target_data)),
            random_state=42,
        )
        axis.scatter(
            plot_data["actual"],
            plot_data["prediction"],
            alpha=0.2,
            s=10,
            color="#3973ac",
            edgecolors="none",
        )
        bounds = np.concatenate(
            [
                target_data["actual"].to_numpy(),
                target_data["prediction"].to_numpy(),
            ]
        )
        lower, upper = float(bounds.min()), float(bounds.max())
        axis.plot([lower, upper], [lower, upper], "--", color="#d95f59")
        axis.set_title(TARGET_LABELS[target])
        axis.set_xlabel("ค่าจริง")
        axis.set_ylabel("ค่าพยากรณ์")
        axis.grid(alpha=0.2)
    figure.suptitle("ค่าจริงเทียบค่าพยากรณ์ — ชุดทดสอบปี 2026")
    figure.tight_layout()
    figure.savefig(actual_prediction_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, target in zip(axes, TARGET_ORDER):
        residuals = test_predictions.loc[
            test_predictions["target"] == target,
            "residual",
        ]
        axis.hist(residuals, bins=40, color="#4472a1", alpha=0.85)
        axis.axvline(0, color="#d95f59", linestyle="--")
        axis.set_title(TARGET_LABELS[target])
        axis.set_xlabel("ค่าพยากรณ์ − ค่าจริง")
        axis.set_ylabel("จำนวนตัวอย่าง")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("การกระจายของค่าคลาดเคลื่อน — ชุดทดสอบปี 2026")
    figure.tight_layout()
    figure.savefig(residual_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_monthly_rmse(
    monthly_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    month_labels = [
        "ม.ค.",
        "ก.พ.",
        "มี.ค.",
        "เม.ย.",
        "พ.ค.",
        "มิ.ย.",
        "ก.ค.",
        "ส.ค.",
        "ก.ย.",
        "ต.ค.",
        "พ.ย.",
        "ธ.ค.",
    ]
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    for axis, target in zip(axes, TARGET_ORDER):
        target_metrics = monthly_metrics.loc[
            monthly_metrics["target"] == target
        ]
        for split_name, color in (
            ("validation", "#3973ac"),
            ("test", "#e07a36"),
        ):
            split_data = target_metrics.loc[
                target_metrics["split"] == split_name
            ].set_index("month")["rmse"]
            axis.plot(
                split_data.reindex(range(1, 13)).index,
                split_data.reindex(range(1, 13)).values,
                marker="o",
                label=SPLIT_LABELS[split_name],
                color=color,
            )
        axis.set_title(TARGET_LABELS[target])
        axis.set_xticks(range(1, 13), month_labels)
        axis.tick_params(axis="x", rotation=45)
        axis.set_ylabel("RMSE (ยิ่งต่ำยิ่งดี)")
        axis.grid(alpha=0.2)
    axes[0].legend()
    figure.suptitle("ความคลาดเคลื่อนแยกตามเดือน")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _plot_district_rmse(
    district_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    test_metrics = district_metrics.loc[
        district_metrics["split"] == "test"
    ]
    figure, axes = plt.subplots(1, 3, figsize=(16, 6))
    for axis, target in zip(axes, TARGET_ORDER):
        worst = (
            test_metrics.loc[test_metrics["target"] == target]
            .nlargest(5, "rmse")
            .sort_values("rmse")
        )
        labels = worst["province"].astype(str) + " — " + worst[
            "district"
        ].astype(str)
        axis.barh(labels, worst["rmse"], color="#d95f59")
        axis.set_title(TARGET_LABELS[target])
        axis.set_xlabel("RMSE")
        axis.grid(axis="x", alpha=0.2)
    figure.suptitle("5 อำเภอที่มี RMSE สูงสุดในชุดทดสอบปี 2026")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def generate_report(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    regression_metrics = pd.read_csv(results_dir / "regression_metrics.csv")
    classification_metrics = pd.read_csv(
        results_dir / "classification_metrics.csv"
    )
    selected_models = pd.read_csv(
        results_dir / "best_models_selected_by_validation.csv"
    )
    summary = json.loads(
        (results_dir / "run_summary.json").read_text(encoding="utf-8")
    )

    selected_predictions = _read_selected_predictions(
        results_dir,
        selected_models,
    )
    paired_predictions = _add_persistence_baseline(
        selected_predictions
    ).dropna(subset=["persistence_prediction"])
    baseline_metrics = _baseline_comparison_metrics(paired_predictions)
    monthly_metrics = _grouped_regression_metrics(
        selected_predictions,
        ["split", "target", "month"],
    )
    district_metrics = _grouped_regression_metrics(
        selected_predictions,
        ["split", "target", "province", "district"],
    )

    regression_plot = "regression_metrics.png"
    _plot_regression_metrics(
        regression_metrics,
        reports_dir / regression_plot,
    )
    classification_plot = "classification_metrics.png"
    _plot_classification_metrics(
        classification_metrics,
        reports_dir / classification_plot,
    )
    confusion_images: dict[str, str] = {}
    for split_name, suffix in SPLIT_SUFFIXES.items():
        matrix = pd.read_csv(
            results_dir / f"volatility_confusion_matrix_{suffix}.csv",
            index_col=0,
        )
        image_name = f"volatility_confusion_matrix_{suffix}.png"
        _plot_confusion_matrix(
            matrix,
            split_name,
            reports_dir / image_name,
        )
        confusion_images[split_name] = image_name
    alert_plot = "anomaly_alert_counts.png"
    alert_counts = _plot_alert_counts(
        results_dir,
        reports_dir / alert_plot,
    )
    baseline_plot = "persistence_baseline_comparison.png"
    _plot_baseline_comparison(
        baseline_metrics,
        reports_dir / baseline_plot,
    )
    actual_prediction_plot = "test_actual_vs_predicted.png"
    residual_plot = "test_residual_distribution.png"
    test_predictions = selected_predictions.loc[
        selected_predictions["split"] == "test"
    ]
    _plot_prediction_diagnostics(
        test_predictions,
        reports_dir / actual_prediction_plot,
        reports_dir / residual_plot,
    )
    monthly_plot = "monthly_rmse.png"
    _plot_monthly_rmse(
        monthly_metrics,
        reports_dir / monthly_plot,
    )
    district_plot = "district_rmse_test.png"
    _plot_district_rmse(
        district_metrics,
        reports_dir / district_plot,
    )

    def table_html(frame: pd.DataFrame) -> str:
        table = frame.to_html(
            index=False,
            border=0,
            classes="metrics",
            escape=True,
            float_format=lambda value: f"{value:.3f}",
        )
        return f'<div class="table-wrap">{table}</div>'

    regression_display = regression_metrics.assign(
        model=regression_metrics["model"].map(MODEL_LABELS),
        target=regression_metrics["target"].map(TARGET_LABELS),
        split=regression_metrics["split"].map(SPLIT_LABELS),
    ).rename(
        columns={
            "model": "โมเดล",
            "split": "ชุดข้อมูล",
            "target": "เป้าหมาย",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
        }
    )
    selected_display = selected_models.assign(
        model=selected_models["model"].map(MODEL_LABELS),
        target=selected_models["target"].map(TARGET_LABELS),
    )[
        [
            "target",
            "model",
            "mae_validation",
            "rmse_validation",
            "r2_validation",
            "mae_test",
            "rmse_test",
            "r2_test",
        ]
    ].rename(
        columns={
            "target": "เป้าหมาย",
            "model": "โมเดลที่เลือก",
            "mae_validation": "MAE ปี 2025",
            "rmse_validation": "RMSE ปี 2025",
            "r2_validation": "R² ปี 2025",
            "mae_test": "MAE ปี 2026",
            "rmse_test": "RMSE ปี 2026",
            "r2_test": "R² ปี 2026",
        }
    )
    target_positions = {
        target: index for index, target in enumerate(TARGET_ORDER)
    }
    selected_display["_order"] = selected_models["target"].map(
        target_positions
    )
    selected_display = selected_display.sort_values("_order").drop(
        columns="_order"
    )
    regression_html = table_html(regression_display)
    selected_html = table_html(selected_display)

    classification_display = classification_metrics.copy()
    classification_display["model"] = "XGBoost"
    classification_display["split"] = classification_display["split"].map(
        SPLIT_LABELS
    )
    classification_display = classification_display.rename(
        columns={
            "model": "โมเดล",
            "split": "ชุดข้อมูล",
            "accuracy": "Accuracy",
            "macro_f1": "Macro F1",
            "volatility_low_threshold": "เกณฑ์แบ่งระดับต่ำ",
            "volatility_high_threshold": "เกณฑ์แบ่งระดับสูง",
        }
    )
    classification_html = table_html(classification_display)

    alert_display = alert_counts.rename(
        columns={
            "split": "ชุดข้อมูล",
            "heatwave": "คลื่นความร้อน",
            "storm_like_proxy": "อากาศคล้ายพายุ (proxy)",
            "other_anomaly": "ความผิดปกติอื่น",
        }
    )
    alert_html = table_html(alert_display)

    baseline_display = baseline_metrics.copy()
    baseline_display["split"] = baseline_display["split"].map(SPLIT_LABELS)
    baseline_display["target"] = baseline_display["target"].map(
        TARGET_LABELS
    )
    baseline_display = baseline_display.rename(
        columns={
            "split": "ชุดข้อมูล",
            "target": "เป้าหมาย",
            "model": "วิธีพยากรณ์",
            "n": "จำนวนตัวอย่าง",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
        }
    )
    baseline_html = table_html(baseline_display)

    month_names = [
        "มกราคม",
        "กุมภาพันธ์",
        "มีนาคม",
        "เมษายน",
        "พฤษภาคม",
        "มิถุนายน",
        "กรกฎาคม",
        "สิงหาคม",
        "กันยายน",
        "ตุลาคม",
        "พฤศจิกายน",
        "ธันวาคม",
    ]
    monthly_peaks = pd.concat(
        [
            group.nlargest(1, "rmse")
            for _, group in monthly_metrics.groupby(
                ["split", "target"],
                observed=True,
                sort=True,
            )
        ],
        ignore_index=True,
    )
    monthly_peaks["split"] = monthly_peaks["split"].map(SPLIT_LABELS)
    monthly_peaks["target"] = monthly_peaks["target"].map(TARGET_LABELS)
    monthly_peaks["month"] = monthly_peaks["month"].map(
        lambda value: month_names[int(value) - 1]
    )
    monthly_peaks = monthly_peaks.rename(
        columns={
            "split": "ชุดข้อมูล",
            "target": "เป้าหมาย",
            "month": "เดือนที่ RMSE สูงสุด",
            "n": "จำนวนตัวอย่าง",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
        }
    )
    monthly_display = monthly_metrics.copy()
    monthly_display["split"] = monthly_display["split"].map(SPLIT_LABELS)
    monthly_display["target"] = monthly_display["target"].map(TARGET_LABELS)
    monthly_display["month"] = monthly_display["month"].map(
        lambda value: month_names[int(value) - 1]
    )
    monthly_display = monthly_display.rename(
        columns={
            "split": "ชุดข้อมูล",
            "target": "เป้าหมาย",
            "month": "เดือน",
            "n": "จำนวนตัวอย่าง",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
        }
    )

    test_district_metrics = district_metrics.loc[
        district_metrics["split"] == "test"
    ]
    district_worst = pd.concat(
        [
            group.nlargest(3, "rmse")
            for _, group in test_district_metrics.groupby(
                "target",
                observed=True,
                sort=True,
            )
        ],
        ignore_index=True,
    )
    district_worst["location"] = (
        district_worst["province"].astype(str)
        + " — "
        + district_worst["district"].astype(str)
    )
    district_worst["target"] = district_worst["target"].map(TARGET_LABELS)
    district_worst_display = district_worst[
        ["target", "location", "n", "mae", "rmse", "r2"]
    ].rename(
        columns={
            "target": "เป้าหมาย",
            "location": "จังหวัด — อำเภอ",
            "n": "จำนวนตัวอย่าง",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
        }
    )
    district_all_display = district_metrics.copy()
    district_all_display["split"] = district_all_display["split"].map(
        SPLIT_LABELS
    )
    district_all_display["target"] = district_all_display["target"].map(
        TARGET_LABELS
    )
    district_all_display["location"] = (
        district_all_display["province"].astype(str)
        + " — "
        + district_all_display["district"].astype(str)
    )
    district_all_display = district_all_display[
        ["split", "target", "location", "n", "mae", "rmse", "r2"]
    ].rename(
        columns={
            "split": "ชุดข้อมูล",
            "target": "เป้าหมาย",
            "location": "จังหวัด — อำเภอ",
            "n": "จำนวนตัวอย่าง",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
        }
    )

    baseline_test = baseline_metrics.loc[
        baseline_metrics["split"] == "test"
    ]
    baseline_summaries = []
    selected_model_by_target = selected_models.set_index("target")["model"]
    for target in TARGET_ORDER:
        target_metrics = baseline_test.loc[
            baseline_test["target"] == target
        ].set_index("model")
        model_name = target_metrics.index[
            target_metrics.index != "Persistence (ค่าจริงวันก่อนหน้า)"
        ][0]
        model_rmse = target_metrics.loc[model_name, "rmse"]
        persistence_rmse = target_metrics.loc[
            "Persistence (ค่าจริงวันก่อนหน้า)",
            "rmse",
        ]
        if persistence_rmse > 0:
            relative_change = (
                persistence_rmse - model_rmse
            ) / persistence_rmse * 100
            if relative_change >= 0:
                comparison = f"RMSE ต่ำกว่า baseline {relative_change:.1f}%"
            else:
                comparison = (
                    f"RMSE สูงกว่า baseline {abs(relative_change):.1f}%"
                )
        else:
            comparison = "baseline มี RMSE เป็นศูนย์ จึงคำนวณสัดส่วนเปรียบเทียบไม่ได้"
        baseline_summaries.append(
            f"<li><strong>{TARGET_LABELS[target]}:</strong> "
            f"{MODEL_LABELS[selected_model_by_target[target]]} "
            f"{comparison} บนตัวอย่างชุดเดียวกัน</li>"
        )
    baseline_summary_html = "\n".join(baseline_summaries)

    test_through = summary["test_data_through"]
    page = f"""<!doctype html>
<html lang="th">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="สรุปผลการทดลองพยากรณ์อากาศและการตรวจจับความผิดปกติ">
  <title>สรุปผลการวิเคราะห์สภาพอากาศ</title>
  <style>
    :root {{ color-scheme: light; --ink: #20242a; --muted: #526170; --blue: #19324d; --line: #d7dce2; --panel: #f5f8fb; }}
    body {{ font: 16px/1.7 Tahoma, "Leelawadee UI", sans-serif; margin: 0 auto; max-width: 1120px; padding: 0 1.2rem 3rem; color: var(--ink); }}
    h1, h2, h3 {{ color: var(--blue); line-height: 1.35; }}
    h1 {{ font-size: clamp(1.8rem, 4vw, 2.6rem); margin-bottom: .4rem; }}
    h2 {{ margin-top: 2.5rem; border-bottom: 2px solid #e5ebf1; padding-bottom: .4rem; }}
    h3 {{ margin-top: 1.8rem; }}
    p, li {{ max-width: 88ch; }}
    .hero {{ padding: 2.2rem 0 1rem; }}
    .subtitle, .muted {{ color: var(--muted); }}
    nav {{ position: sticky; top: 0; z-index: 2; background: #fff; border-block: 1px solid var(--line); padding: .65rem 0; display: flex; flex-wrap: wrap; gap: .45rem 1rem; }}
    nav a {{ color: #15598a; text-decoration: none; font-weight: 600; }}
    nav a:hover {{ text-decoration: underline; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin: 1.2rem 0; }}
    .card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 1rem; }}
    .card strong {{ display: block; color: var(--blue); font-size: 1.12rem; }}
    .note {{ background: #fff4d6; border-left: 5px solid #d59b23; padding: .85rem 1rem; margin: 1rem 0; }}
    .takeaway {{ background: #edf7f0; border-left: 5px solid #4d9560; padding: .85rem 1rem; margin: 1rem 0; }}
    .table-wrap {{ overflow-x: auto; margin: .8rem 0 1.2rem; }}
    .metrics {{ border-collapse: collapse; width: 100%; min-width: 640px; }}
    .metrics th, .metrics td {{ border: 1px solid var(--line); padding: .55rem .65rem; text-align: left; vertical-align: top; }}
    .metrics th {{ background: #edf2f7; }}
    .metrics tr:nth-child(even) {{ background: #fafbfd; }}
    figure {{ margin: 1rem 0 1.5rem; }}
    figure img {{ display: block; max-width: 100%; height: auto; margin: .5rem auto; border: 1px solid #e1e5ea; }}
    figcaption {{ color: var(--muted); font-size: .94rem; }}
    .split {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; }}
    details {{ background: #fff; border: 1px solid var(--line); border-radius: 8px; padding: .7rem .9rem; margin: 1rem 0; }}
    summary {{ color: var(--blue); cursor: pointer; font-weight: 700; }}
    .timeline {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: .8rem; margin: 1rem 0; }}
    .timeline div {{ background: var(--panel); border-top: 4px solid #3973ac; padding: .8rem; }}
    code {{ background: #f0f2f4; padding: .1rem .25rem; }}
    footer {{ border-top: 1px solid var(--line); margin-top: 3rem; padding-top: 1rem; color: var(--muted); }}
    @media (max-width: 600px) {{ body {{ padding-inline: .8rem; }} nav {{ position: static; }} }}
  </style>
</head>
<body>
  <header class="hero">
    <p class="subtitle">รายงานผลการทดลองข้อมูลสภาพอากาศระดับอำเภอ-วัน</p>
    <h1>พยากรณ์อากาศและตรวจจับความผิดปกติ</h1>
    <p>อ่านภาพรวมและข้อสรุปได้ก่อน แล้วจึงเปิดดูกราฟและตารางรายละเอียดตามต้องการ</p>
  </header>
  <nav aria-label="สารบัญ">
    <a href="#overview">ภาพรวม</a>
    <a href="#method">วิธีทดลอง</a>
    <a href="#regression">พยากรณ์ต่อเนื่อง</a>
    <a href="#baseline">เทียบ baseline</a>
    <a href="#diagnostics">วิเคราะห์ข้อผิดพลาด</a>
    <a href="#classification">จำแนกความผันผวน</a>
    <a href="#anomalies">แจ้งเตือนความผิดปกติ</a>
    <a href="#next-steps">งานต่อยอด</a>
  </nav>

  <main>
    <section id="overview">
      <h2>สรุปผลสำคัญ</h2>
      <div class="cards">
        <div class="card"><strong>ฝึกสอน</strong>{summary['training_target_year_range'][0]}–{summary['training_target_year_range'][1]} · {summary['training_samples']:,} ตัวอย่าง</div>
        <div class="card"><strong>ตรวจสอบ</strong>ปี 2025 · {summary['validation_samples']:,} ตัวอย่าง</div>
        <div class="card"><strong>ทดสอบ</strong>ปี 2026 ถึง {test_through} · {summary['test_samples']:,} ตัวอย่าง</div>
      </div>
      <p>ระบบพยากรณ์ค่าของวันถัดไปจากข้อมูลวันปัจจุบันและ 6 วันก่อนหน้า เลือกโมเดลด้วยผลปี 2025 แล้วรายงานผลที่กันไว้ในปี 2026</p>
      <div class="takeaway"><strong>โมเดลที่เลือกและผลบนชุดทดสอบ</strong>{selected_html}</div>
      <p class="note"><strong>ข้อจำกัดสำคัญ:</strong> ET0 เป็นค่าประมาณอ้างอิง ไม่ใช่การวัดจริง; การแจ้งเตือนคล้ายพายุเป็น proxy เพราะไม่มีข้อมูลฝนและความกดอากาศ; ผลปี 2026 เป็นข้อมูลบางส่วนถึง {test_through} จึงไม่ควรเทียบกับผลเต็มปีโดยตรง</p>
    </section>

    <section id="method">
      <h2>ข้อมูลและหลักการแบ่งชุด</h2>
      <div class="timeline">
        <div><strong>Train · 2020–2024</strong><br>ใช้ฝึกโมเดลและคำนวณ scaler/เกณฑ์ต่าง ๆ</div>
        <div><strong>Validation · 2025</strong><br>ใช้เลือกโมเดลและกำหนดจุดหยุดฝึก LSTM</div>
        <div><strong>Test · 2026</strong><br>กันไว้ประเมินผลหลังเลือกโมเดลแล้ว</div>
      </div>
      <p>การแบ่งใช้วันที่ของเป้าหมายตามลำดับเวลา ไม่สุ่มสลับแถว เพื่อไม่ให้ข้อมูลอนาคตปะปนในชุดฝึก หน่วยข้อมูลคือหนึ่งอำเภอในหนึ่งวัน โดยนำตัวแปรรายวันย้อนหลัง 7 วันมาทำนายวันถัดไป</p>
      <p>เปรียบเทียบการพยากรณ์ต่อเนื่อง 4 วิธี ได้แก่ Multiple Linear Regression, LightGBM, XGBoost และ Multi-Output LSTM ซึ่ง LSTM พยากรณ์ทั้ง 3 เป้าหมายพร้อมกัน</p>
    </section>

    <section id="regression">
      <h2>1. งานพยากรณ์ค่าต่อเนื่อง</h2>
      <p>ตารางสรุปแสดงโมเดลที่ชนะในแต่ละเป้าหมาย โดยเลือกจาก RMSE ของ Validation ปี 2025 และนำโมเดลเดียวกันไปวัดบน Test ปี 2026</p>
      <ul>
        <li><strong>MAE:</strong> ขนาดความคลาดเคลื่อนเฉลี่ย; ยิ่งต่ำยิ่งดี และมีหน่วยเดียวกับเป้าหมาย</li>
        <li><strong>RMSE:</strong> คล้าย MAE แต่ลงโทษความผิดพลาดขนาดใหญ่มากกว่า; ยิ่งต่ำยิ่งดี</li>
        <li><strong>R²:</strong> ใกล้ 1 หมายถึงอธิบายความแปรปรวนได้ดี; 0 ใกล้เคียงการทำนายด้วยค่าเฉลี่ย และอาจติดลบได้</li>
      </ul>
      <figure><img src="{regression_plot}" alt="กราฟเปรียบเทียบ MAE, RMSE และ R² ของโมเดลแต่ละชนิด"></figure>
      <div class="takeaway">ค่า MAE/RMSE ต่ำกว่า 1 ไม่ใช่คะแนนที่ขาดจาก 1 แต่เป็นความคลาดเคลื่อนในหน่วยจริง ส่วน R² จึงเป็นค่าที่ควรดูว่ามากและใกล้ 1 เพียงใด</div>
      <details>
        <summary>ดูผลของทุกโมเดลและทุกชุดข้อมูล</summary>
        {regression_html}
      </details>
    </section>

    <section id="baseline">
      <h2>2. เทียบกับ baseline: ใช้ค่าจริงของวันก่อนหน้า</h2>
      <p><strong>Persistence baseline</strong> ไม่ได้ฝึกโมเดล แต่ใช้ค่าจริงของเป้าหมายในวันก่อนหน้าเป็นคำทำนายของวันนี้ เป็นจุดอ้างอิงง่าย ๆ ว่าโมเดลซับซ้อนช่วยได้มากกว่าการคาดว่าอากาศจะคงเดิมหรือไม่</p>
      <p>การเทียบนี้ใช้เฉพาะตัวอย่างที่มีค่าจริงของวันก่อนหน้า และใช้แถวเดียวกันทั้งสองวิธี จึงเปรียบเทียบ RMSE ได้อย่างเป็นธรรม</p>
      <figure><img src="{baseline_plot}" alt="เปรียบเทียบ RMSE ระหว่างโมเดลที่เลือกกับการใช้ค่าจริงวันก่อนหน้า"></figure>
      <ul>{baseline_summary_html}</ul>
      {baseline_html}
    </section>

    <section id="diagnostics">
      <h2>3. ดูข้อผิดพลาดตามค่าจริง เวลา และพื้นที่</h2>
      <h3>ค่าจริงเทียบค่าพยากรณ์</h3>
      <p>แต่ละจุดแทนตัวอย่างในชุดทดสอบปี 2026; เส้นประคือแนวที่ค่าพยากรณ์ตรงกับค่าจริงพอดี จุดที่อยู่ใกล้เส้นหมายถึงทำนายได้ใกล้เคียง</p>
      <figure><img src="{actual_prediction_plot}" alt="กราฟค่าจริงเทียบค่าพยากรณ์ของชุดทดสอบ แยกตามเป้าหมาย"></figure>
      <h3>การกระจายของ residuals</h3>
      <p>Residual คำนวณเป็นค่าพยากรณ์ลบค่าจริง ถ้ากระจุกใกล้ศูนย์แสดงว่าความคลาดเคลื่อนส่วนใหญ่มีขนาดเล็ก; อยู่ด้านบวกคือทำนายสูงเกินจริง และด้านลบคือต่ำเกินจริง</p>
      <figure><img src="{residual_plot}" alt="ฮิสโตแกรม residuals แยกตามเป้าหมาย"></figure>
      <h3>ความคลาดเคลื่อนรายเดือน</h3>
      <p>กราฟแสดง RMSE ของโมเดลที่เลือกในแต่ละเดือน เดือนที่มี RMSE สูงสุดอาจเป็นช่วงที่สภาพอากาศเปลี่ยนแปลงยากกว่า แต่ควรตรวจจำนวนตัวอย่างและข้อมูลประกอบก่อนสรุปสาเหตุ</p>
      <figure><img src="{monthly_plot}" alt="RMSE รายเดือนของปี validation และ test"></figure>
      <p>เดือนที่มี RMSE สูงสุดในแต่ละช่วง:</p>
      {table_html(monthly_peaks)}
      <details>
        <summary>ดู RMSE, MAE และจำนวนตัวอย่างของทุกเดือน</summary>
        {table_html(monthly_display)}
      </details>
      <h3>ความแตกต่างระหว่างอำเภอ</h3>
      <p>กราฟด้านล่างแสดง 5 อำเภอที่มี RMSE สูงสุดต่อเป้าหมายใน Test ปี 2026 เพื่อชี้ว่าค่าเฉลี่ยรวมอาจซ่อนพื้นที่ที่ทำนายยากได้</p>
      <figure><img src="{district_plot}" alt="ห้าอำเภอที่มี RMSE สูงสุด แยกตามเป้าหมาย"></figure>
      {table_html(district_worst_display)}
      <details>
        <summary>ดูผลแยกตามทุกจังหวัด อำเภอ และชุดข้อมูล</summary>
        {table_html(district_all_display)}
      </details>
    </section>

    <section id="classification">
      <h2>4. จำแนกกลุ่มความผันผวน</h2>
      <p>XGBoost Classifier จัดระดับความเปลี่ยนแปลงของวันถัดไปเป็น ต่ำ/ปานกลาง/สูง โดยจุดตัดมาจากข้อมูล Train ปี 2020–2024</p>
      <ul>
        <li><strong>Accuracy:</strong> สัดส่วนตัวอย่างที่จำแนกถูกทั้งหมด</li>
        <li><strong>Macro F1:</strong> ค่าเฉลี่ย F1 ของแต่ละชั้น ให้น้ำหนักแต่ละชั้นเท่ากัน จึงช่วยดูว่ารุ่นทำงานกับชั้นส่วนน้อยได้หรือไม่</li>
      </ul>
      <p>ค่าจุดตัดในตารางเป็นเกณฑ์แบ่งคะแนนความผันผวน ไม่ใช่ความน่าจะเป็นของการเกิดเหตุการณ์</p>
      <figure><img src="{classification_plot}" alt="กราฟ Accuracy และ Macro F1 ของตัวจำแนก"></figure>
      {classification_html}
      <p><strong>วิธีอ่าน Confusion Matrix:</strong> แถวคือระดับจริง คอลัมน์คือระดับที่โมเดลทำนาย ตัวเลขบนแนวทแยงคือทำนายถูก ส่วนตัวเลขนอกแนวทแยงคือสับสนระหว่างระดับ</p>
      <div class="split">
        <figure><img src="{confusion_images['validation']}" alt="Confusion Matrix ชุดตรวจสอบปี 2025"><figcaption>ชุดตรวจสอบปี 2025</figcaption></figure>
        <figure><img src="{confusion_images['test']}" alt="Confusion Matrix ชุดทดสอบปี 2026"><figcaption>ชุดทดสอบปี 2026</figcaption></figure>
      </div>
    </section>

    <section id="anomalies">
      <h2>5. ตรวจจับความผิดปกติและแจ้งเตือน</h2>
      <p>Isolation Forest เรียนรู้รูปแบบปกติจากปี 2020–2024 แล้วให้คะแนนข้อมูลในปี 2025 และ 2026 ส่วนรายการแจ้งเตือนใช้เกณฑ์ต่อไปนี้:</p>
      <ul>
        <li><strong>คลื่นความร้อน:</strong> อุณหภูมิสูงสุดรายวันถึงหรือเกินเปอร์เซ็นไทล์ที่ 95 ของอำเภอนั้นอย่างน้อย 3 วันติดต่อกัน</li>
        <li><strong>อากาศคล้ายพายุ (proxy):</strong> เป็น anomaly และมีลมแรงผิดปกติ หรือมีเมฆมากร่วมกับรังสีดวงอาทิตย์ต่ำผิดปกติ</li>
        <li><strong>ความผิดปกติอื่น:</strong> ถูก Isolation Forest ระบุว่าผิดปกติ แต่ไม่เข้ากฎสองประเภทข้างต้น</li>
      </ul>
      <p class="note">จำนวนในตารางเป็นรายการแจ้งเตือนจากเกณฑ์ ไม่ใช่จำนวนพายุที่ยืนยันแล้ว ชุดข้อมูลไม่มีปริมาณฝนและความกดอากาศ จึงไม่สามารถยืนยันพายุได้</p>
      <figure><img src="{alert_plot}" alt="จำนวนรายการแจ้งเตือนแต่ละประเภทในชุด validation และ test"></figure>
      {alert_html}
    </section>

    <section id="next-steps">
      <h2>แนวทางต่อยอดที่น่าสนใจ</h2>
      <ol>
        <li>เพิ่มข้อมูลวัดจริง เช่น ฝนและความกดอากาศ เพื่อประเมินหรือยืนยันการเตือนพายุได้ตรงขึ้น</li>
        <li>ติดตามผลปี 2026 เมื่อข้อมูลครบปี และทดสอบซ้ำกับปีใหม่เพื่อดูว่าโมเดลทนต่อการเปลี่ยนแปลงตามเวลาได้หรือไม่</li>
        <li>ตรวจสอบอำเภอ/เดือนที่มี error สูง และพิจารณาตัวแปรเฉพาะพื้นที่หรือฤดูกาล</li>
        <li>พิจารณาช่วงความไม่แน่นอนของคำพยากรณ์ ก่อนนำค่าไปใช้ตัดสินใจจริง</li>
      </ol>
    </section>
  </main>
  <footer>
    <p>ผลลัพธ์แบบเครื่องอ่านได้อยู่ใน <code>../results/</code> รายงานนี้ทำงานแบบไฟล์ HTML ในเครื่องและไม่ส่งข้อมูลไปยังบริการ AI ภายนอก</p>
  </footer>
</body>
</html>
"""
    report_path = reports_dir / "index.html"
    report_path.write_text(page, encoding="utf-8")
    return report_path
