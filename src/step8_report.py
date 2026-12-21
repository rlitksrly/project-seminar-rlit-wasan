"""Step 8 - Report tables, comparison plots (P1/P2) and results/final_report.md.

Inputs
  results/tables/01..13 (created by Steps 1-7)
  artifacts/predictions/step4/{val,test}_{mlr,lgbm,xgb}.parquet
  artifacts/predictions/step5/{val,test}_lstm.parquet
  artifacts/predictions/step6_daily_predictions.parquet, step6_metrics.json, step7_metrics.json
  artifacts/predictions/shap_values_*.npz, shap_classifier.npz
  artifacts/interim/location_master.parquet, features_hourly.parquet
  artifacts/predictions/step4_metrics.json

Writes
  results/tables/15_best_model_scorecard.csv
  results/figures/F01 ... F16 PNG (300 dpi, English labels)
  results/final_report.md

Run: venv/Scripts/python.exe -u -m src.step8_report
"""
from __future__ import annotations

import calendar
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    SEASON_ORDER,
    SPLIT_ORDER,
    ensure_dir,
    load_config,
    output_path,
    resolve_path,
    set_seed,
)
from src.common.config import season_id_lookup
from src.step4_regression import (
    MODEL_ORDER,
    PRIMARY_TARGETS,
    TARGET_MODULE,
    TARGET_SHORT,
    log,
)

MODELS = ["mlr", "lgbm", "xgb", "lstm"]
MODEL_LABELS = {"mlr": "MLR", "lgbm": "LightGBM", "xgb": "XGBoost", "lstm": "LSTM"}
MODEL_COLORS = {"mlr": "#7f7f7f", "lgbm": "#2ca02c", "xgb": "#1f77b4", "lstm": "#d62728"}
SEASON_COLORS = {"cool": "#4c72b0", "hot": "#dd8452", "rainy": "#55a868"}
TARGET_LABELS = {
    "target_p_pv": "M1 Solar: P_PV (kW/kWp)",
    "target_cloud_cover": "M2 Microclimate: cloud cover (%)",
    "target_et0_h": "M3 Agriculture: ET0 (mm/h)",
    "target_cdh_hour": "M4 Cooling: CDH (°C·h)",
}
UNITS = {
    "target_p_pv": "kW/kWp",
    "target_cloud_cover": "%",
    "target_et0_h": "mm/h",
    "target_cdh_hour": "°C·h",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def save_fig(fig, path: Path, dpi: int = 300):
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    """Simple GitHub-flavored markdown table (no tabulate dependency)."""
    if df is None or len(df) == 0:
        return "(no rows)\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    vals.append("")
                elif abs(v) >= 100:
                    vals.append(f"{v:.2f}")
                elif abs(v) >= 1:
                    vals.append(f"{v:.3f}")
                else:
                    vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def load_regression_table(cfg) -> pd.DataFrame:
    return pd.read_csv(resolve_path(cfg, cfg["paths"]["results_tables_dir"]) / "05_model_comparison_regression.csv")


def load_meta_short(cfg) -> pd.DataFrame:
    """district_id -> province, district, latitude, longitude."""
    return pq.read_table(output_path(cfg, "location_master")).to_pandas()


def best_model_per_target(t5: pd.DataFrame):
    test = t5[(t5.split == "test") & (t5.model.isin(MODELS))]
    out = {}
    for target in PRIMARY_TARGETS:
        sub = test[test.target == target].sort_values("RMSE")
        if len(sub):
            out[target] = (str(sub.iloc[0]["model"]), float(sub.iloc[0]["RMSE"]))
    return out


def load_pred_column(cfg, model: str, split: str, short: str, extra=()):
    if model == "lstm":
        path = resolve_path(cfg, cfg["paths"]["predictions_dir"]) / "step5" / f"{split}_lstm.parquet"
    else:
        path = resolve_path(cfg, cfg["paths"]["predictions_dir"]) / "step4" / f"{split}_{model}.parquet"
    cols = ["target_time", "district_id", f"y_true_{short}", f"pred_{short}", *extra]
    df = pq.read_table(path, columns=cols).to_pandas()
    return df


# =========================================================================== figures
def fig_f01(cfg, figdir, ctx):
    path = output_path(cfg, "features_hourly")
    t = pq.read_table(path, columns=["time"])["time"].to_numpy()
    years = t.astype("datetime64[Y]").astype(int) + 1970
    months = t.astype("datetime64[M]").astype(int) % 12 + 1
    codes = years * 100 + months
    uniq, counts = np.unique(codes, return_counts=True)
    cnt = {(int(u // 100), int(u % 100)): int(c) for u, c in zip(uniq, counts)}
    yr_list = list(range(2015, 2027))
    mat = np.full((len(yr_list), 12), np.nan)
    max_date = pd.Timestamp(str(cfg["input"]["time_max"]))
    min_date = pd.Timestamp(str(cfg["input"]["time_min"]))
    for iy, y in enumerate(yr_list):
        for m in range(1, 13):
            days = calendar.monthrange(y, m)[1]
            first = pd.Timestamp(year=y, month=m, day=1)
            last = pd.Timestamp(year=y, month=m, day=days)
            if last < min_date or first > max_date:
                continue
            lo = max(first, min_date)
            hi = min(last, max_date + pd.Timedelta(hours=23))
            if hi < lo:
                continue
            exp_days = (hi.normalize() - lo.normalize()).days + 1
            exp = 93 * exp_days * 24
            got = cnt.get((y, m), 0)
            mat[iy, m - 1] = 100.0 * got / exp
    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=95, vmax=100)
    ax.set_xticks(range(12)); ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_yticks(range(len(yr_list))); ax.set_yticklabels(yr_list)
    ax.set_title("F01 Data coverage: hourly completeness (%) — 93 districts x hours per month")
    ax.grid(False)
    for iy in range(len(yr_list)):
        for m in range(12):
            if np.isfinite(mat[iy, m]):
                ax.text(m, iy, f"{mat[iy, m]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if mat[iy, m] > 98 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Completeness (%)")
    save_fig(fig, figdir / "F01_data_coverage.png")


def fig_f02(cfg, figdir, ctx):
    t5 = ctx["t5"]
    test = t5[t5.split == "test"]
    metrics = ["MAE", "RMSE", "R2"]
    models = [m for m in MODELS if m in set(test.model)]
    fig, axes = plt.subplots(4, 3, figsize=(14, 12))
    for i, target in enumerate(PRIMARY_TARGETS):
        for j, metric in enumerate(metrics):
            ax = axes[i, j]
            vals = []
            for m in models:
                sub = test[(test.target == target) & (test.model == m)]
                vals.append(float(sub[metric].iloc[0]) if len(sub) else np.nan)
            x = np.arange(len(models))
            bars = ax.bar(x, vals, color=[MODEL_COLORS[m] for m in models], width=0.65)
            ax.set_xticks(x); ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=15)
            if metric == "R2":
                ax.set_ylim(max(0.0, np.nanmin(vals) - 0.03), 1.0)
            ax.set_title(f"{TARGET_LABELS[target].split(':')[0]} — {metric}")
            ax.set_ylabel(metric)
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    txt = f"{v:.2f}" if metric == "R2" else (f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}")
                    ax.text(b.get_x() + b.get_width() / 2, v, txt, ha="center", va="bottom", fontsize=7)
    fig.suptitle("F02 Regression model comparison — test split 2026 (n = 787,896; 93 districts)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_fig(fig, figdir / "F02_model_comparison_regression.png")


def fig_f03(cfg, figdir, ctx):
    t6 = pd.read_csv(resolve_path(cfg, cfg["paths"]["results_tables_dir"]) / "06_model_comparison_daylight.csv")
    test = t6[t6.split == "test"]
    models = [m for m in MODELS if m in set(test.model)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for j, metric in enumerate(["MAE", "RMSE", "R2"]):
        ax = axes[j]
        w = 0.36
        x = np.arange(len(models))
        for off, subset, col, hatch in ((-w / 2, "all", "#4c72b0", None), (w / 2, "daylight", "#9ecae1", "//")):
            vals = []
            for m in models:
                sub = test[(test.model == m) & (test.subset == subset)]
                vals.append(float(sub[metric].iloc[0]) if len(sub) else np.nan)
            bars = ax.bar(x + off, vals, width=w, color=col, hatch=hatch, label=subset, edgecolor="black", linewidth=0.4)
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if metric != "R2" else f"{v:.3f}",
                            ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=10)
        ax.set_title(f"P_PV {metric}: all rows vs daylight")
        ax.set_ylabel(metric)
        if metric == "R2":
            ax.set_ylim(0.93, 1.0)
        if j == 0:
            ax.legend(title="Test rows")
    fig.suptitle("F03 Solar P_PV — all test rows (n=787,896) vs daylight rows P_PV>0 (n=417,753; 53.0%)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, figdir / "F03_solar_daylight_comparison.png")


def fig_f04(cfg, figdir, ctx):
    master = ctx["master"]
    district = 0
    name = master.loc[master.district_id == district, "district"].iloc[0]
    prov = master.loc[master.district_id == district, "province"].iloc[0]
    win_start = pd.Timestamp("2026-06-01")
    win_end = pd.Timestamp("2026-06-15")
    for target in PRIMARY_TARGETS:
        short = TARGET_SHORT[target]
        frames = {}
        for m in MODELS:
            try:
                df = load_pred_column(cfg, m, "test", short)
            except Exception:
                continue
            d0 = df[df.district_id == district].copy()
            d0["target_time"] = pd.to_datetime(d0["target_time"])
            d0 = d0[(d0.target_time >= win_start) & (d0.target_time < win_end)].sort_values("target_time")
            frames[m] = d0
        if not frames:
            continue
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
        ref = frames[next(iter(frames))]
        ax1.plot(ref.target_time, ref[f"y_true_{short}"], color="black", lw=2.2, label="Actual", zorder=5)
        for m, d0 in frames.items():
            ax1.plot(d0.target_time, d0[f"pred_{short}"], lw=1.1, alpha=0.9,
                     color=MODEL_COLORS[m], label=MODEL_LABELS[m])
            ax2.plot(d0.target_time, d0[f"pred_{short}"] - d0[f"y_true_{short}"], lw=0.9, alpha=0.8,
                     color=MODEL_COLORS[m], label=MODEL_LABELS[m])
        ax1.set_ylabel(f"{TARGET_LABELS[target].split(': ')[1]}")
        ax1.set_title(f"F04 Actual vs predicted — {TARGET_LABELS[target]} — {prov}: {name} (district {district}), 2026-06-01..14")
        ax1.legend(loc="upper right", ncol=5, frameon=False)
        ax2.axhline(0, color="black", lw=0.8)
        ax2.set_ylabel("Error (pred - actual)")
        ax2.set_xlabel("Target hour (Asia/Bangkok)")
        fig.autofmt_xdate()
        fig.tight_layout()
        save_fig(fig, figdir / f"F04_actual_vs_predicted_{short}.png")


def fig_f05(cfg, figdir, ctx):
    best = ctx["best"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, target in enumerate(PRIMARY_TARGETS):
        ax = axes[i // 2, i % 2]
        short = TARGET_SHORT[target]
        model = best[target][0]
        df = load_pred_column(cfg, model, "test", short)
        y = df[f"y_true_{short}"].to_numpy(np.float64)
        p = df[f"pred_{short}"].to_numpy(np.float64)
        hb = ax.hexbin(y, p, gridsize=70, bins="log", cmap="viridis", mincnt=1)
        vmax = max(np.nanmax(y), np.nanmax(p)); vmin = min(np.nanmin(y), np.nanmin(p))
        ax.plot([vmin, vmax], [vmin, vmax], color="red", lw=1.2, ls="--", label="y = x")
        r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
        mae = np.mean(np.abs(p - y))
        ax.set_title(f"{TARGET_LABELS[target]} — best: {MODEL_LABELS[model]}")
        ax.text(0.04, 0.94, f"n = {len(y):,}\nR² = {r2:.4f}\nMAE = {mae:.4f}", transform=ax.transAxes,
                va="top", fontsize=8.5, bbox=dict(boxstyle="round", fc="white", alpha=0.8))
        ax.set_xlabel(f"Actual ({UNITS[target]})"); ax.set_ylabel(f"Predicted ({UNITS[target]})")
        ax.legend(loc="lower right", frameon=False)
        fig.colorbar(hb, ax=ax, label="log10(count)")
    fig.suptitle("F05 Predicted vs actual density — test split 2026 (best model per target)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, figdir / "F05_scatter_pred_vs_actual.png")


def fig_f06(cfg, figdir, ctx):
    t7 = pd.read_csv(resolve_path(cfg, cfg["paths"]["results_tables_dir"]) / "07_model_comparison_by_season.csv")
    test = t7[t7.split == "test"]
    models = [m for m in MODELS if m in set(test.model)]
    fig, axes = plt.subplots(4, 2, figsize=(13, 15), sharex=True)
    seasons = SEASON_ORDER
    for i, target in enumerate(PRIMARY_TARGETS):
        for j, metric in enumerate(["MAE", "RMSE"]):
            ax = axes[i, j]
            w = 0.8 / max(len(models), 1)
            x = np.arange(len(seasons))
            for k, m in enumerate(models):
                vals = []
                for s in seasons:
                    sub = test[(test.target == target) & (test.model == m) & (test.season == s)]
                    vals.append(float(sub[metric].iloc[0]) if len(sub) else np.nan)
                ax.bar(x - 0.4 + w * (k + 0.5), vals, width=w, color=MODEL_COLORS[m], label=MODEL_LABELS[m])
            ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in seasons])
            ax.set_title(f"{TARGET_LABELS[target].split(':')[0]} — {metric} by season")
            ax.set_ylabel(f"{metric} ({UNITS[target]})")
            if i == 0 and j == 0:
                ax.legend(ncol=2, frameon=False)
    fig.suptitle("F06 Error by season — test split 2026 (Cool Nov-Feb / Hot Mar-May / Rainy Jun-Oct)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_fig(fig, figdir / "F06_error_by_season.png")


def fig_f07(cfg, figdir, ctx):
    master = ctx["master"]
    best = ctx["best"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, target in enumerate(PRIMARY_TARGETS):
        ax = axes[i // 2, i % 2]
        short = TARGET_SHORT[target]
        model = best[target][0]
        df = load_pred_column(cfg, model, "test", short)
        df["abs_err"] = (df[f"pred_{short}"] - df[f"y_true_{short}"]).abs()
        g = df.groupby("district_id")["abs_err"].mean().rename("mae").reset_index()
        g = g.merge(master[["district_id", "latitude", "longitude", "province", "district"]], on="district_id")
        sc = ax.scatter(g.longitude, g.latitude, c=g.mae, cmap="viridis", s=38, edgecolor="black", linewidth=0.3)
        fig.colorbar(sc, ax=ax, label=f"District MAE ({UNITS[target]})")
        ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
        ax.set_title(f"{TARGET_LABELS[target].split(':')[0]} — district MAE ({MODEL_LABELS[model]}, {short})")
        for _, r in g.sort_values("mae", ascending=False).head(3).iterrows():
            ax.annotate(r.district, (r.longitude, r.latitude), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    fig.suptitle("F07 Spatial distribution of test MAE by district (best model per target)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, figdir / "F07_spatial_error_map.png")


def fig_f08(cfg, figdir, ctx):
    s6 = ctx["s6"]
    clf = s6["classifier"]["test"]
    cm = np.array(clf["confusion_counts"], dtype=float)
    cmn = np.array(clf["confusion_normalized"], dtype=float)
    classes = ["Cloudy", "Partly", "Clear"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})
    im = ax1.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax1.set_xticks(range(3)); ax1.set_xticklabels(classes); ax1.set_yticks(range(3)); ax1.set_yticklabels(classes)
    ax1.set_xlabel("Predicted class"); ax1.set_ylabel("True class")
    ax1.set_title(f"Confusion matrix — test 2026 (n={clf['n']:,}; macro-F1={clf['macro_f1']:.3f})")
    ax1.grid(False)
    for i in range(3):
        for j in range(3):
            ax1.text(j, i, f"{int(cm[i, j]):,}\n({cmn[i, j]*100:.1f}%)", ha="center", va="center",
                     color="white" if cmn[i, j] > 0.55 else "black", fontsize=8.5)
    fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.02, label="Row-normalised rate")
    pc = clf["per_class"]
    x = np.arange(3); w = 0.25
    for k, (metric, col) in enumerate((("precision", "#4c72b0"), ("recall", "#dd8452"), ("f1", "#55a868"))):
        vals = [pc[c][metric] for c in classes]
        ax2.bar(x - w + k * w, vals, width=w, color=col, label=metric.capitalize())
    ax2.set_xticks(x); ax2.set_xticklabels(classes)
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("Score")
    ax2.set_title("Per-class precision / recall / F1 — test 2026")
    ax2.legend(frameon=False, ncol=3)
    fig.suptitle("F08 Clearness-class classification (day-ahead XGBoost, Module 5 Risk)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, figdir / "F08_confusion_matrix.png")


def fig_f09(cfg, figdir, ctx):
    master = ctx["master"]
    pred = ctx["daily_pred"]
    test = pred[pred["split"].astype(str) == "test"].copy()
    test["target_date"] = pd.to_datetime(test["target_date"])
    counts = test.groupby("district_id")["anomaly_flag"].sum()
    district = int(counts.idxmax()) if len(counts) and counts.max() > 0 else 0
    d = test[test.district_id == district].sort_values("target_date")
    name = master.loc[master.district_id == district, "district"].iloc[0]
    prov = master.loc[master.district_id == district, "province"].iloc[0]
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.plot(d.target_date, d["kt_day"], color="#1f77b4", lw=1.0, label="Daily clearness index Kt")
    ax2 = ax.twinx()
    ax2.plot(d.target_date, d["anomaly_score"], color="#bbbbbb", lw=0.8, label="Anomaly score (-score_samples)")
    ax2.set_ylabel("Anomaly score (higher = more anomalous)", color="#777777")
    ax2.grid(False)
    fl = d[d.anomaly_flag == 1]
    ax.scatter(fl.target_date, fl["kt_day"], color="#d62728", marker="x", s=26, label=f"Flagged anomalies (n={len(fl)})", zorder=5)
    ax.set_ylabel("Kt (daily)"); ax.set_xlabel("Target date (2026)")
    ax.set_title(f"F09 Isolation Forest anomalies — {prov}: {name} (district {district}) — test 2026")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, ncol=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    save_fig(fig, figdir / "F09_anomaly_timeseries.png")


def fig_f10(cfg, figdir, ctx):
    master = ctx["master"]
    pred = ctx["daily_pred"]
    test = pred[pred["split"].astype(str) == "test"].copy()
    test["target_date"] = pd.to_datetime(test["target_date"])
    test["month"] = test["target_date"].dt.month
    piv = test.pivot_table(index="district_id", columns="month", values="anomaly_flag", aggfunc="mean").reindex(index=range(93), columns=range(1, 13))
    piv = piv.fillna(0) * 100.0
    fig, ax = plt.subplots(figsize=(11, 12))
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="magma", vmin=0, vmax=max(5.0, float(np.nanmax(piv.to_numpy()))))
    ax.set_xticks(range(12)); ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_yticks(range(0, 93, 5))
    ax.set_yticklabels([f"{master.loc[master.district_id == i, 'province'].iloc[0][:14]}: {master.loc[master.district_id == i, 'district'].iloc[0]}" for i in range(0, 93, 5)], fontsize=6.3)
    ax.set_xlabel("Month (2026)"); ax.set_ylabel("District (every 5th labelled)")
    ax.set_title("F10 Isolation Forest flagged rate (%) by month × district — test 2026")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Flagged rate (%)")
    save_fig(fig, figdir / "F10_anomaly_by_month_district.png")


def fig_f11(cfg, figdir, ctx):
    pred_root = resolve_path(cfg, cfg["paths"]["predictions_dir"])
    rng = np.random.default_rng(42)
    for target in PRIMARY_TARGETS:
        short = TARGET_SHORT[target]
        p = pred_root / f"shap_values_{short}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        sv = z["shap_values"].astype(np.float32)
        X = z["X_sample"].astype(np.float32)
        names = [str(x) for x in z["feature_names"]]
        model = str(z["model"])
        top = np.argsort(-np.abs(sv).mean(axis=0))[:15]
        fig, ax = plt.subplots(figsize=(10, 8))
        for rank, j in enumerate(top[::-1]):
            y = rank + (rng.random(len(sv)) - 0.5) * 0.7
            fv = X[:, j]
            lo, hi = np.percentile(fv, [5, 95])
            norm = np.clip((fv - lo) / max(hi - lo, 1e-9), 0, 1)
            sc = ax.scatter(sv[:, j], y, c=norm, cmap="coolwarm", s=4, alpha=0.55, linewidths=0, rasterized=True)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(range(15)); ax.set_yticklabels([names[j] for j in top[::-1]])
        xlim = np.percentile(sv[:, top], [0.5, 99.5])
        ax.set_xlim(xlim[0], xlim[1])
        ax.set_xlabel("SHAP value (impact on model output)")
        ax.set_title(f"F11 SHAP summary — {TARGET_LABELS[target]} — winner {MODEL_LABELS[model]}, test 2026 sample (n={len(sv):,})")
        cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
        cb.set_label("Feature value (low → high, 5-95 pct scaled)")
        save_fig(fig, figdir / f"F11_shap_summary_{short}.png")


def fig_f12(cfg, figdir, ctx):
    t13 = ctx["t13"]
    reg = t13[t13.module != "module5_risk"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for i, target in enumerate(PRIMARY_TARGETS):
        ax = axes[i // 2, i % 2]
        sub = reg[reg.target == target]
        top_feats = sub[(sub.season == "all")].sort_values("rank_global").head(8)["feature"].tolist()
        piv = sub[sub.feature.isin(top_feats) & sub.season.isin(SEASON_ORDER)].pivot_table(
            index="feature", columns="season", values="mean_abs_shap", aggfunc="mean"
        ).reindex(index=top_feats, columns=SEASON_ORDER)
        vals = piv.to_numpy(np.float64)
        im = ax.imshow(vals, aspect="auto", cmap="viridis")
        ax.set_xticks(range(3)); ax.set_xticklabels([s.capitalize() for s in SEASON_ORDER])
        ax.set_yticks(range(len(top_feats))); ax.set_yticklabels(top_feats, fontsize=8)
        ax.set_title(f"{TARGET_LABELS[target].split(':')[0]} — mean |SHAP| by season")
        ax.grid(False)
        vmax = np.nanmax(vals)
        for r in range(vals.shape[0]):
            for c in range(vals.shape[1]):
                ax.text(c, r, f"{vals[r, c]:.2g}", ha="center", va="center", fontsize=7,
                        color="white" if vals[r, c] < 0.55 * vmax else "black")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="mean |SHAP|")
    fig.suptitle("F12 SHAP seasonal importance (top 8 features per module; test sample, Cool/Hot/Rainy)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_fig(fig, figdir / "F12_shap_seasonal_importance.png")


def fig_f13(cfg, figdir, ctx):
    pred_root = resolve_path(cfg, cfg["paths"]["predictions_dir"])
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(4, 3, figsize=(15, 16))
    for i, target in enumerate(PRIMARY_TARGETS):
        short = TARGET_SHORT[target]
        p = pred_root / f"shap_values_{short}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        sv = z["shap_values"].astype(np.float32); X = z["X_sample"].astype(np.float32)
        names = [str(x) for x in z["feature_names"]]
        seasons = z["season_codes"].astype(np.int8)
        top = np.argsort(-np.abs(sv).mean(axis=0))[:3]
        sel = rng.choice(len(sv), size=min(4000, len(sv)), replace=False)
        for k, j in enumerate(top):
            ax = axes[i, k]
            for s_idx, sname in enumerate(SEASON_ORDER):
                m = sel[seasons[sel] == s_idx]
                ax.scatter(X[m, j], sv[m, j], s=4, alpha=0.45, color=SEASON_COLORS[sname], label=sname.capitalize())
            ax.axhline(0, color="black", lw=0.6)
            ax.set_xlabel(names[j]); ax.set_ylabel("SHAP value")
            ax.set_title(f"{target.split('_', 1)[1]} — {names[j]}")
            if i == 0 and k == 0:
                ax.legend(frameon=False, markerscale=3)
    fig.suptitle("F13 SHAP dependence — top 3 features per module (test sample, colored by season)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_fig(fig, figdir / "F13_shap_dependence_top.png")


def fig_f14(cfg, figdir, ctx):
    pred_root = resolve_path(cfg, cfg["paths"]["predictions_dir"])
    p = pred_root / "shap_values_p_pv.npz"
    if not p.exists():
        return
    z = np.load(p, allow_pickle=True)
    sv = z["shap_values"].astype(np.float32); X = z["X_sample"].astype(np.float32)
    y = z["y_true"].astype(np.float32); names = [str(x) for x in z["feature_names"]]
    model = str(z["model"])
    i_high = int(np.argmax(y))
    i_low = int(np.argmin(y))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, idx, label in ((axes[0], i_high, "highest P_PV sample"), (axes[1], i_low, "lowest P_PV sample")):
        contrib = sv[idx]
        top = np.argsort(-np.abs(contrib))[:10]
        vals = contrib[top][::-1]
        feat_names = [f"{names[j]}={X[idx, j]:.3g}" for j in top[::-1]]
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in vals]
        ax.barh(range(len(vals)), vals, color=colors, edgecolor="black", linewidth=0.3)
        ax.set_yticks(range(len(vals))); ax.set_yticklabels(feat_names, fontsize=7.5)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("SHAP contribution (kW/kWp)")
        ax.set_title(f"{label}: actual={y[idx]:.3f}, sum(SHAP)={contrib.sum():.3f}")
    fig.suptitle(f"F14 SHAP waterfall-style contributions — Module 1 P_PV ({MODEL_LABELS.get(model, model)}, test sample)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, figdir / "F14_shap_waterfall_case.png")


def fig_f15(cfg, figdir, ctx):
    t5 = ctx["t5"]; t15 = ctx["t15"]
    test = t5[t5.split == "test"]
    models = [m for m in MODELS if m in set(test.model)]
    r2 = np.full((len(PRIMARY_TARGETS), len(models)), np.nan)
    rmse = np.full_like(r2, np.nan)
    for i, target in enumerate(PRIMARY_TARGETS):
        for j, m in enumerate(models):
            sub = test[(test.target == target) & (test.model == m)]
            if len(sub):
                r2[i, j] = float(sub["R2"].iloc[0]); rmse[i, j] = float(sub["RMSE"].iloc[0])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    im = ax1.imshow(r2, cmap="RdYlGn", vmin=np.nanmin(r2), vmax=1.0, aspect="auto")
    ax1.set_xticks(range(len(models))); ax1.set_xticklabels([MODEL_LABELS[m] for m in models])
    ax1.set_yticks(range(len(PRIMARY_TARGETS)))
    ax1.set_yticklabels([TARGET_LABELS[t].split(":")[0] for t in PRIMARY_TARGETS])
    ax1.set_title("Test R² by module and model")
    ax1.grid(False)
    for i in range(len(PRIMARY_TARGETS)):
        for j in range(len(models)):
            if np.isfinite(r2[i, j]):
                ax1.text(j, i, f"{r2[i, j]:.4f}", ha="center", va="center", fontsize=8.5)
    fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.02, label="R²")
    ranks = np.full_like(rmse, np.nan)
    for i in range(len(PRIMARY_TARGETS)):
        order = np.argsort(np.argsort(rmse[i])) + 1
        ranks[i] = order
    im2 = ax2.imshow(ranks, cmap="RdYlGn_r", vmin=1, vmax=len(models), aspect="auto")
    ax2.set_xticks(range(len(models))); ax2.set_xticklabels([MODEL_LABELS[m] for m in models])
    ax2.set_yticks(range(len(PRIMARY_TARGETS)))
    ax2.set_yticklabels([TARGET_LABELS[t].split(":")[0] for t in PRIMARY_TARGETS])
    ax2.set_title("Test RMSE rank (1 = best) with RMSE value")
    ax2.grid(False)
    for i in range(len(PRIMARY_TARGETS)):
        for j in range(len(models)):
            if np.isfinite(rmse[i, j]):
                ax2.text(j, i, f"#{int(ranks[i, j])}\n{rmse[i, j]:.4f}", ha="center", va="center", fontsize=8.5)
    fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.02, label="RMSE rank")
    fig.suptitle("F15 Model scorecard — test split 2026", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, figdir / "F15_model_scorecard.png")


def fig_f16(cfg, figdir, ctx):
    cards = [
        ("INPUT (read-only, D:\\seminar)", "data/2015_2025/*.parquet (8.97M rows)\ndata/2026_present/*.parquet (0.79M rows)\nlocations.csv (93 districts, 9 provinces)"),
        ("STEP 1 — Load, Merge, Validate", "schema + dtype contract\ntimezone Asia/Bangkok wall-clock\nmerge + sort (district, time)\n01_data_integrity_report.csv (32/32)"),
        ("STEP 2 — Feature Engineering", "M1 Solar: POA, T_cell, P_PV, ramp\nM2 Microclimate: Haversine IDW lags\nM3 Agri: FAO-56 ET0 + EDDI drought\nM4 Cooling: Heat Index + CDH\nM5 Risk: Kt + 3-class label"),
        ("STEP 3 — Framing & Temporal Split", "cyclic (hour/doy/month), lags 1,2,3,24\nrolling 3h/24h, targets at t+1h\nTrain 2015-24 | Val 2025 | Test 2026\nno shuffle; scaler fit on train only"),
        ("STEP 4-5 — Regression Models", "MLR (streaming Gram, full train)\nLightGBM, XGBoost (stride-5 subsample)\nMulti-Output LSTM (lazy windows, 1-in-101)\nmetrics: MAE, RMSE, R² (+daylight P_PV)"),
        ("STEP 6 — Risk Models", "XGBoost 3-class classifier (day-ahead Kt)\nbalanced class weights, early stopping\nIsolation Forest (contamination 1%)\n08-12: metrics, confusion, anomalies"),
        ("STEP 7 — Explainability", "SHAP TreeExplainer on winning GBDT\n30k season-stratified test sample\nSHAP by season (Cool/Hot/Rainy)\n13_shap_importance_by_season.csv"),
        ("STEP 8 — Report & Plots", "15_best_model_scorecard.csv\nF01-F16 figures (300 dpi, English)\nfinal_report.md with tables & figures"),
    ]
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
    fig.suptitle("Multi-Domain Spatio-Temporal Forecasting System — Offline Pipeline (9 lower-northern provinces)", fontsize=13, y=0.98)
    boxes = []
    w, h = 3.55, 2.55
    xs = [0.35, 4.15, 7.95, 11.75]
    ys = [5.85, 1.15]
    for idx, (title, body) in enumerate(cards):
        col = idx % 4; row = idx // 4
        x = xs[col]; y = ys[row]
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                             linewidth=1.2, edgecolor="#2b4c7e", facecolor="#eef3fa" if (idx % 2 == 0) else "#f7fbf4")
        ax.add_patch(box)
        ax.text(x + 0.16, y + h - 0.22, title, fontsize=9.8, fontweight="bold", color="#1f3864", va="top")
        ax.text(x + 0.16, y + h - 0.62, body, fontsize=7.6, color="#222222", va="top", linespacing=1.45)
        boxes.append((x, y, w, h))
    # arrows: top row left->right
    for i in range(3):
        x0 = xs[i] + w; x1 = xs[i + 1]
        ax.add_patch(FancyArrowPatch((x0 + 0.04, ys[0] + h / 2), (x1 - 0.04, ys[0] + h / 2),
                                     arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#2b4c7e"))
    # transition from top-right (STEP7) down to bottom-right? flow: STEP 7 -> STEP 8 is bottom row left->right; make snake:
    # STEP 4-5 -> STEP 6 -> STEP 7 -> STEP 8 all in order: top row idx 4,5,6 then bottom row idx 7.
    ax.add_patch(FancyArrowPatch((xs[3] + w / 2, ys[0] - 0.05), (xs[3] + w / 2, ys[1] + h + 0.05),
                                 arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#2b4c7e"))
    for i in range(3):
        x0 = xs[i] + w; x1 = xs[i + 1]
        ax.add_patch(FancyArrowPatch((x0 + 0.04, ys[1] + h / 2), (x1 - 0.04, ys[1] + h / 2),
                                     arrowstyle="-|>", mutation_scale=14, lw=1.4, color="#2b4c7e"))
    ax.text(8.0, 0.45, "Forecast target: t + 1 hour  |  CPU-only, memory-conscious  |  no daily pipeline, no GitHub Actions, no deployment",
            ha="center", fontsize=8.5, color="#444444")
    fig.savefig(figdir / "F16_pipeline_diagram.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    t0 = time.time()
    tables_dir = resolve_path(cfg, cfg["paths"]["results_tables_dir"])
    figdir = ensure_dir(resolve_path(cfg, cfg["paths"]["results_figures_dir"]))
    pred_root = resolve_path(cfg, cfg["paths"]["predictions_dir"])

    master = load_meta_short(cfg)
    t5 = load_regression_table(cfg)
    best = best_model_per_target(t5)
    s6 = json.load(open(pred_root / "step6_metrics.json", encoding="utf-8"))
    t13 = pd.read_csv(tables_dir / "13_shap_importance_by_season.csv")
    daily_pred = pq.read_table(pred_root / "step6_daily_predictions.parquet").to_pandas()
    ctx = {"master": master, "t5": t5, "best": best, "s6": s6, "t13": t13, "daily_pred": daily_pred}
    log(f"[step8] best models per target: {best}")

    # ------------------------------------------------------------ table 15 scorecard
    test = t5[t5.split == "test"]
    rows15 = []
    for target in PRIMARY_TARGETS:
        row = {"module": TARGET_MODULE[target], "target": target, "task": "regression"}
        rm = {m: test[(test.target == target) & (test.model == m)] for m in MODELS}
        if any(len(x) for x in rm.values()):
            best_m = min([m for m in MODELS if len(rm[m])], key=lambda m: float(rm[m]["RMSE"].iloc[0]))
            bsub = rm[best_m]
            row.update({
                "best_model": best_m,
                "best_MAE": round(float(bsub["MAE"].iloc[0]), 6),
                "best_RMSE": round(float(bsub["RMSE"].iloc[0]), 6),
                "best_R2": round(float(bsub["R2"].iloc[0]), 6),
                "best_accuracy": np.nan, "best_macro_f1": np.nan,
            })
            for m in MODELS:
                row[f"{m.upper()}_RMSE"] = round(float(rm[m]["RMSE"].iloc[0]), 6) if len(rm[m]) else np.nan
                row[f"{m.upper()}_R2"] = round(float(rm[m]["R2"].iloc[0]), 6) if len(rm[m]) else np.nan
            row["n_test"] = int(bsub["n"].iloc[0])
            row["notes"] = "best model = lowest test RMSE among MLR/LightGBM/XGBoost/LSTM"
        rows15.append(row)
    cls_test = s6["classifier"]["test"]
    rows15.append({
        "module": "module5_risk", "target": "target_kt_class", "task": "classification",
        "best_model": "xgb_classifier",
        "best_MAE": np.nan, "best_RMSE": np.nan, "best_R2": np.nan,
        "best_accuracy": round(float(cls_test["accuracy"]), 6),
        "best_macro_f1": round(float(cls_test["macro_f1"]), 6),
        "MLR_RMSE": np.nan, "LGBM_RMSE": np.nan, "XGB_RMSE": np.nan, "LSTM_RMSE": np.nan,
        "MLR_R2": np.nan, "LGBM_R2": np.nan, "XGB_R2": np.nan, "LSTM_R2": np.nan,
        "n_test": int(cls_test["n"]),
        "notes": "accuracy and macro-F1 on day-ahead daily 3-class clearness (test 2026)",
    })
    cols15 = ["module", "target", "task", "best_model", "best_MAE", "best_RMSE", "best_R2",
              "best_accuracy", "best_macro_f1", "MLR_RMSE", "LGBM_RMSE", "XGB_RMSE", "LSTM_RMSE",
              "MLR_R2", "LGBM_R2", "XGB_R2", "LSTM_R2", "n_test", "notes"]
    t15 = pd.DataFrame(rows15).reindex(columns=cols15)
    t15.to_csv(tables_dir / "15_best_model_scorecard.csv", index=False, encoding="utf-8-sig")
    ctx["t15"] = t15
    log("[step8] wrote 15_best_model_scorecard.csv")

    # ------------------------------------------------------------ figures
    figs = [
        ("F01_data_coverage.png", lambda: fig_f01(cfg, figdir, ctx)),
        ("F02_model_comparison_regression.png", lambda: fig_f02(cfg, figdir, ctx)),
        ("F03_solar_daylight_comparison.png", lambda: fig_f03(cfg, figdir, ctx)),
        ("F04_actual_vs_predicted_*.png", lambda: fig_f04(cfg, figdir, ctx)),
        ("F05_scatter_pred_vs_actual.png", lambda: fig_f05(cfg, figdir, ctx)),
        ("F06_error_by_season.png", lambda: fig_f06(cfg, figdir, ctx)),
        ("F07_spatial_error_map.png", lambda: fig_f07(cfg, figdir, ctx)),
        ("F08_confusion_matrix.png", lambda: fig_f08(cfg, figdir, ctx)),
        ("F09_anomaly_timeseries.png", lambda: fig_f09(cfg, figdir, ctx)),
        ("F10_anomaly_by_month_district.png", lambda: fig_f10(cfg, figdir, ctx)),
        ("F11_shap_summary_*.png", lambda: fig_f11(cfg, figdir, ctx)),
        ("F12_shap_seasonal_importance.png", lambda: fig_f12(cfg, figdir, ctx)),
        ("F13_shap_dependence_top.png", lambda: fig_f13(cfg, figdir, ctx)),
        ("F14_shap_waterfall_case.png", lambda: fig_f14(cfg, figdir, ctx)),
        ("F15_model_scorecard.png", lambda: fig_f15(cfg, figdir, ctx)),
        ("F16_pipeline_diagram.png", lambda: fig_f16(cfg, figdir, ctx)),
    ]
    failed = []
    for name, fn in figs:
        t1 = time.time()
        try:
            fn()
            log(f"[step8] figure {name} done ({time.time() - t1:.1f}s)")
        except Exception as e:  # keep going, report failures
            failed.append((name, repr(e)))
            log(f"[step8] ERROR figure {name}: {e!r}")
            plt.close("all")
    if failed:
        log(f"[step8] failed figures: {failed}")

    # ------------------------------------------------------------ final report
    write_final_report(cfg, tables_dir, figdir, ctx)
    log("[step8] wrote results/final_report.md")
    log(f"[step8] done in {time.time() - t0:.1f}s; figures failed={len(failed)}")
    return 0


def write_final_report(cfg, tables_dir: Path, figdir: Path, ctx: dict):
    t5 = ctx["t5"]; t15 = ctx["t15"]; s6 = ctx["s6"]; t13 = ctx["t13"]
    t4 = pd.read_csv(tables_dir / "04_split_summary.csv")
    t6 = pd.read_csv(tables_dir / "06_model_comparison_daylight.csv")
    t8 = pd.read_csv(tables_dir / "08_classification_metrics.csv")
    t9 = pd.read_csv(tables_dir / "09_confusion_matrix.csv")
    t10 = pd.read_csv(tables_dir / "10_confusion_matrix_normalized.csv")
    t11 = pd.read_csv(tables_dir / "11_anomaly_summary.csv")
    t12 = pd.read_csv(tables_dir / "12_top_anomalies.csv")
    qc01 = pd.read_csv(tables_dir / "01_data_integrity_report.csv")
    qc02 = pd.read_csv(tables_dir / "02_feature_qc_report.csv")
    qc05 = pd.read_csv(tables_dir / "05_step3_qc_report.csv")
    s7 = json.load(open(resolve_path(cfg, cfg["paths"]["predictions_dir"]) / "step7_metrics.json", encoding="utf-8"))

    test5 = t5[t5.split == "test"].copy()
    test5_show = test5[["module", "target", "model", "n", "MAE", "RMSE", "R2", "train_seconds", "best_iteration"]].copy()
    test5_show["best_iteration"] = test5_show["best_iteration"].fillna(-1)
    dl = t6[t6.split == "test"].copy()

    lines = []
    lines.append("# รายงานสรุปผล — ระบบพยากรณ์และวิเคราะห์เชิงพื้นที่และเวลาแบบครบวงจร")
    lines.append("")
    lines.append("Multi-Domain Spatio-Temporal Forecasting System — 9 จังหวัดภาคเหนือตอนล่าง (93 อำเภอ), ข้อมูลรายชั่วโมง 2015-01-01 ถึง 2026-12-19 (Asia/Bangkok), Offline Pipeline (CPU-only)")
    lines.append("")
    lines.append(f"สร้างรายงานเมื่อ: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("## 1. บทสรุปผู้บริหาร")
    lines.append("")
    lines.append("- ข้อมูลตั้งต้น 9,756,072 แถว (93 อำเภอ x 104,904 ชั่วโมง) ครบทุกช่อง ไม่มี missing; QC ผ่าน 32/32 (Step 1), 18/18 (Step 2), 13/13 (Step 3)")
    lines.append("- โมเดลถดถอย 4 โมดูล (M1 P_PV ที่ t+1h, M2 cloud_cover, M3 ET0, M4 CDH) เปรียบเทียบ MLR / LightGBM / XGBoost / Multi-Output LSTM")
    best_txt = "; ".join([f"{TARGET_MODULE[r.target]}: {r.best_model} (RMSE {r.best_RMSE:.4f}, R² {r.best_R2:.4f})" for _, r in t15[t15.task == "regression"].iterrows()])
    lines.append(f"- ผู้ชนะต่อโมดูล (test 2026, RMSE ต่ำสุด): {best_txt}")
    cls_row = t15[t15.task == "classification"].iloc[0]
    lines.append(f"- โมดูล 5 (Risk): XGBoost 3-class classifier test accuracy={cls_row.best_accuracy:.4f}, macro-F1={cls_row.best_macro_f1:.4f}; Isolation Forest (contamination 1%) ใช้ตรวจ anomalous days")
    lines.append("- ข้อจำกัดสำคัญ: target ทั้งหมดเป็น physics-derived proxy จากตัวแปรอากาศชุดเดียวกับ input (ไม่ใช่ค่าที่วัดจากโรงไฟฟ้า/เซนเซอร์) และ horizon = 1 ชั่วโมง")
    lines.append("")
    lines.append("## 2. ข้อมูลและการแบ่งช่วงเวลา")
    lines.append("")
    lines.append("ตาราง 04_split_summary.csv:")
    lines.append("")
    lines.append(md_table(t4))
    lines.append(f"QC summaries — Step 1: {int(qc01['passed'].sum())}/{len(qc01)} passed; Step 2: {int(qc02['passed'].sum())}/{len(qc02)}; Step 3: {int(qc05['passed'].sum())}/{len(qc05)}")
    lines.append("")
    lines.append("## 3. ผลการเปรียบเทียบโมเดลถดถอย (test 2026, n=787,896)")
    lines.append("")
    lines.append(md_table(test5_show))
    lines.append("")
    lines.append("Daylight subset ของ P_PV (target_p_pv > 0; 417,753 แถว = 53.02% ของ test):")
    lines.append("")
    lines.append(md_table(dl[["model", "subset", "n", "share_pct", "MAE", "RMSE", "R2"]]))
    lines.append("")
    lines.append("ตารางคะแนนสรุป (15_best_model_scorecard.csv):")
    lines.append("")
    lines.append(md_table(t15))
    lines.append("")
    lines.append("หมายเหตุวิธีวิทยา: MLR ใช้ train เต็ม 8,151,171 แถว (streaming Gram, 71 numeric features ไม่รวม district_id); "
                 "LightGBM/XGBoost ใช้ systematic subsample 1-in-5 (1,630,235 แถว); "
                 "Multi-Output LSTM ใช้ lazy window sequences ยาว 24 ชม. และ sample 1-in-101 (80,724 endpoints) พร้อม early stopping บน val subset")
    lines.append("")
    lines.append("## 4. โมดูล 5 — Classification และ Anomaly Detection")
    lines.append("")
    lines.append("ตาราง 08_classification_metrics.csv (test):")
    lines.append("")
    lines.append(md_table(t8[t8.split == "test"]))
    lines.append("")
    lines.append("Confusion matrix (test, counts):")
    lines.append("")
    lines.append(md_table(t9[t9.split == "test"]))
    lines.append("")
    lines.append("Confusion matrix (test, row-normalised):")
    lines.append("")
    lines.append(md_table(t10[t10.split == "test"]))
    lines.append("")
    anom_overall = t11[(t11.group_type == "overall")]
    lines.append("Anomaly summary (Isolation Forest, contamination=0.01):")
    lines.append("")
    lines.append(md_table(anom_overall[["split", "n_rows", "n_flagged", "flagged_pct", "mean_anomaly_score"]]))
    diag = s6.get("anomaly", {}).get("diagnostics_test", {})
    lines.append(f"Diagnostics (test): flagged mean Kt_day={diag.get('flagged_mean_kt_day')}, normal mean Kt_day={diag.get('normal_mean_kt_day')}, flagged share within lowest-5% Kt days={diag.get('flagged_share_in_lowest5pct_kt')}")
    lines.append("")
    lines.append("Top anomalies (12_top_anomalies.csv, test top 10):")
    lines.append("")
    lines.append(md_table(t12[t12.split == "test"].head(10)))
    lines.append("")
    lines.append("## 5. SHAP Explainability (13_shap_importance_by_season.csv)")
    lines.append("")
    lines.append("ผู้ชนะ GBDT ที่ใช้อธิบายต่อโมดูล: " + ", ".join([f"{k}: {v['model']}" for k, v in s7.get("winners", {}).items()]))
    lines.append("")
    lines.append("Top 8 features (season = all) ต่อโมดูล:")
    lines.append("")
    top_all = t13[t13.season == "all"].sort_values(["module", "target", "rank_global"])
    top_all = top_all[top_all.rank_global <= 8][["module", "target", "model", "feature", "mean_abs_shap", "rank_global"]]
    lines.append(md_table(top_all))
    lines.append("")
    lines.append("## 6. รายการรูปกราฟ (results/figures, 300 dpi, English labels)")
    lines.append("")
    fig_entries = [
        ("F01_data_coverage.png", "F01 — Hourly completeness by year x month (QC visual)"),
        ("F02_model_comparison_regression.png", "F02 — Regression model comparison (MAE, RMSE, R²; 4 modules)"),
        ("F03_solar_daylight_comparison.png", "F03 — Solar P_PV: all rows vs daylight rows"),
        ("F04_actual_vs_predicted_p_pv.png", "F04 — Actual vs predicted: P_PV (district 0, 14-day test window)"),
        ("F04_actual_vs_predicted_cloud_cover.png", "F04 — Actual vs predicted: cloud cover"),
        ("F04_actual_vs_predicted_et0_h.png", "F04 — Actual vs predicted: ET0"),
        ("F04_actual_vs_predicted_cdh_hour.png", "F04 — Actual vs predicted: CDH"),
        ("F05_scatter_pred_vs_actual.png", "F05 — Predicted vs actual density (best model per target)"),
        ("F06_error_by_season.png", "F06 — Error by season (Cool/Hot/Rainy) per module"),
        ("F07_spatial_error_map.png", "F07 — Spatial distribution of test MAE by district"),
        ("F08_confusion_matrix.png", "F08 — Confusion matrix + per-class precision/recall/F1 (Module 5)"),
        ("F09_anomaly_timeseries.png", "F09 — Isolation Forest anomalies over test 2026 (one district)"),
        ("F10_anomaly_by_month_district.png", "F10 — Anomaly flagged rate by month x district (test 2026)"),
        ("F11_shap_summary_p_pv.png", "F11 — SHAP summary beeswarm: P_PV"),
        ("F11_shap_summary_cloud_cover.png", "F11 — SHAP summary beeswarm: cloud cover"),
        ("F11_shap_summary_et0_h.png", "F11 — SHAP summary beeswarm: ET0"),
        ("F11_shap_summary_cdh_hour.png", "F11 — SHAP summary beeswarm: CDH"),
        ("F12_shap_seasonal_importance.png", "F12 — SHAP seasonal importance (top 8 features per module)"),
        ("F13_shap_dependence_top.png", "F13 — SHAP dependence: top 3 features per module"),
        ("F14_shap_waterfall_case.png", "F14 — SHAP contributions for highest/lowest P_PV test sample"),
        ("F15_model_scorecard.png", "F15 — Model scorecard heatmap (R² and RMSE rank)"),
        ("F16_pipeline_diagram.png", "F16 — Offline pipeline diagram"),
    ]
    for fname, caption in fig_entries:
        if (figdir / fname).exists():
            lines.append(f"### {caption}")
            lines.append("")
            lines.append(f"![{caption}](figures/{fname})")
            lines.append("")
        else:
            lines.append(f"- (missing figure: {fname})")
    lines.append("")
    lines.append("## 7. ไฟล์ผลลัพธ์และที่ตั้ง")
    lines.append("")
    lines.append("- ตาราง: `results/tables/01_data_integrity_report.csv` ... `15_best_model_scorecard.csv`")
    lines.append("- โมเดล: `artifacts/models/step4` (MLR/LightGBM/XGBoost), `artifacts/models/step5/lstm_multioutput.pt`, `artifacts/models/step6` (classifier + IsolationForest)")
    lines.append("- Predictions: `artifacts/predictions/step4`, `step5`, `step6_daily_predictions.parquet`, `step4_metrics.json`, `step6_metrics.json`, `step7_metrics.json`")
    lines.append("- SHAP arrays: `artifacts/predictions/shap_values_*.npz`, `shap_classifier.npz`")
    lines.append("- รูปกราฟ: `results/figures/`")
    lines.append("")
    lines.append("## 8. วิธีรันซ้ำ (offline, จาก D:\\seminar)")
    lines.append("")
    lines.append("```")
    lines.append("venv\\Scripts\\python.exe -u -m src.step1_load_merge")
    lines.append("venv\\Scripts\\python.exe -u -m src.step2_features")
    lines.append("venv\\Scripts\\python.exe -u -m src.step3_frame_split")
    lines.append("venv\\Scripts\\python.exe -u -m src.step4_regression")
    lines.append("venv\\Scripts\\python.exe -u -m src.step5_lstm")
    lines.append("venv\\Scripts\\python.exe -u -m src.step6_risk_models")
    lines.append("venv\\Scripts\\python.exe -u -m src.step7_explain_shap")
    lines.append("venv\\Scripts\\python.exe -u -m src.step8_report")
    lines.append("```")
    lines.append("")
    lines.append("## 9. ข้อจำกัดและข้อควรระวัง")
    lines.append("")
    lines.append("- Target เป็น physics-derived proxy (P_PV, ET0, CDH, Kt, drought) ไม่ใช่ค่าที่วัดจริง; งานนี้ประเมินความสามารถพยากรณ์ล่วงหน้า 1 ชม. ของดัชนีเชิงฟิสิกส์ ไม่ใช่การทำนายโรงไฟฟ้าจริง")
    lines.append("- ไม่มีตัวแปรฝนในข้อมูล → drought index เป็น EDDI-style ET0 anomaly (ไม่ใช่ water balance)")
    lines.append("- Open-Meteo radiation เป็น hourly mean ขณะที่ solar geometry เป็น instantaneous → ช่วงพระอาทิตย์ขึ้น/ตกมีค่าต่างเล็กน้อย")
    lines.append("- CPU-only budget: LightGBM/XGBoost ใช้ 1-in-5 systematic subsample; LSTM ใช้ 1-in-101 sequence endpoints; ทุกโมเดลประเมินบน val/test เต็มชุด")
    lines.append("- Timestamps เก็บเป็น naive local wall-clock + metadata timezone=Asia/Bangkok (ไม่มี DST)")
    lines.append("- best_iteration ของ GBDT หลายตัวชนเพดาน rounds (350) — อาจยังลด loss ได้อีกเล็กน้อยถ้าเพิ่ม rounds")
    lines.append("")

    md_path = resolve_path(cfg, cfg["paths"]["results_tables_dir"]).parent / "final_report.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
