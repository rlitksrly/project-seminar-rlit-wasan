from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "analytics" / "results"
DEFAULT_REPORTS_DIR = ROOT / "analytics" / "reports"
MODEL_LABELS = {
    "multiple_linear_regression": "Linear",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "multi_output_lstm": "LSTM",
}
TARGET_LABELS = {
    "solar_irradiation_mj_m2_day": "Solar irradiation (MJ/m²/day)",
    "temperature_mean_c": "Mean temperature (°C)",
    "et0_fao56_mm_day": "FAO-56 ET0 (mm/day)",
}
SPLIT_LABELS = {
    "validation": "2025 Validation",
    "test": "2026 Test",
}
SPLIT_SUFFIXES = {
    "validation": "2025_validation",
    "test": "2026_test",
}


def _plot_regression_metrics(
    metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    metric_labels = [
        ("mae", "MAE (lower is better)"),
        ("rmse", "RMSE (lower is better)"),
        ("r2", "R² (higher is better)"),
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
    values = matrix.to_numpy()
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(values, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of predictions")
    axis.set_xticks(np.arange(len(matrix.columns)))
    axis.set_yticks(np.arange(len(matrix.index)))
    axis.set_xticklabels(matrix.columns)
    axis.set_yticklabels(matrix.index)
    axis.set_xlabel("Predicted volatility")
    axis.set_ylabel("Actual volatility")
    axis.set_title(f"Volatility confusion matrix — {SPLIT_LABELS[split_name]}")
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
    axis.set_ylabel("Score")
    axis.set_title("Next-day volatility classification")
    axis.legend()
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
    axis.set_ylabel("Alert count")
    axis.set_title("Anomaly alerts by evaluation period")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(
        ["Heatwave", "Storm-like proxy", "Other anomaly"],
        title="Alert type",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return counts_frame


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

    regression_html = regression_metrics.assign(
        model=regression_metrics["model"].map(MODEL_LABELS),
        target=regression_metrics["target"].map(TARGET_LABELS),
        split=regression_metrics["split"].map(SPLIT_LABELS),
    ).to_html(
        index=False,
        classes="metrics",
        float_format=lambda value: f"{value:.3f}",
    )
    selected_html = selected_models.assign(
        model=selected_models["model"].map(MODEL_LABELS),
        target=selected_models["target"].map(TARGET_LABELS),
    ).to_html(
        index=False,
        classes="metrics",
        float_format=lambda value: f"{value:.3f}",
    )
    classification_html = classification_metrics.to_html(
        index=False,
        classes="metrics",
        float_format=lambda value: f"{value:.3f}",
    )
    alert_html = alert_counts.to_html(
        index=False,
        classes="metrics",
    )
    test_through = summary["test_data_through"]
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Weather analytics results</title>
  <style>
    body {{ font: 16px/1.55 system-ui, sans-serif; margin: 2rem auto; max-width: 1200px; padding: 0 1rem; color: #20242a; }}
    h1, h2 {{ color: #19324d; }}
    .note {{ background: #fff4d6; border-left: 4px solid #d59b23; padding: .8rem 1rem; }}
    .metrics {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; }}
    .metrics th, .metrics td {{ border: 1px solid #d7dce2; padding: .45rem .6rem; text-align: left; }}
    .metrics th {{ background: #edf2f7; }}
    img {{ display: block; max-width: 100%; height: auto; margin: 1rem 0 2rem; border: 1px solid #e1e5ea; }}
    .split {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }}
    code {{ background: #f0f2f4; padding: .1rem .25rem; }}
  </style>
</head>
<body>
  <h1>Weather analytics results</h1>
  <p>Data window: {summary['data_year_range'][0]}-{summary['data_year_range'][1]}.
     Train targets: {summary['training_target_year_range'][0]}-{summary['training_target_year_range'][1]};
     validation: 2025; test: 2026 through {test_through}.</p>
  <p>Rows — train: {summary['training_samples']:,},
     validation: {summary['validation_samples']:,},
     test: {summary['test_samples']:,}.</p>
  <p class="note">ET0 is an FAO-56 estimate, not measured evapotranspiration.
     Storm-like alerts are proxies because rainfall and pressure are unavailable.
     The 2026 test period is partial and should not be compared as a full-year score.</p>

  <h2>Regression comparison</h2>
  <p>Model selection uses 2025 validation RMSE; 2026 is held out for final testing.</p>
  <img src="{regression_plot}" alt="Regression metrics by model, target, and split">
  {selected_html}
  <details><summary>All regression metrics</summary>{regression_html}</details>

  <h2>Volatility classification</h2>
  <img src="{classification_plot}" alt="Accuracy and macro F1 by split">
  {classification_html}
  <div class="split">
    <figure><img src="{confusion_images['validation']}" alt="2025 validation confusion matrix"></figure>
    <figure><img src="{confusion_images['test']}" alt="2026 test confusion matrix"></figure>
  </div>

  <h2>Anomaly alerts</h2>
  <img src="{alert_plot}" alt="Heatwave, storm-like proxy, and other anomaly counts">
  {alert_html}

  <p>Machine-readable outputs: <code>../results/</code>.</p>
</body>
</html>
"""
    report_path = reports_dir / "index.html"
    report_path.write_text(page, encoding="utf-8")
    return report_path
