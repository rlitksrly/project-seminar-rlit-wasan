"""Step 7 - SHAP explainability (TreeExplainer) for the winning GBDT per module.

For each primary target (modules 1-4) the better of LightGBM / XGBoost on the
2026 test split (lowest RMSE) is explained on a season-stratified sample of the
test set (30,000 rows by default). Module 5 adds the XGBoost daily clearness
classifier on a class-stratified sample of the test days.

Writes
  results/tables/13_shap_importance_by_season.csv
  artifacts/predictions/shap_values_{p_pv,cloud_cover,et0_h,cdh_hour}.npz
  artifacts/predictions/shap_classifier.npz
  artifacts/predictions/step7_metrics.json

Run: venv/Scripts/python.exe -u -m src.step7_explain_shap
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    SEASON_ORDER,
    ensure_dir,
    ensure_parent,
    load_config,
    output_path,
    resolve_path,
    set_seed,
)
from src.step4_regression import (
    PRIMARY_TARGETS,
    TARGET_MODULE,
    TARGET_SHORT,
    load_meta,
    load_targets,
    log,
)
from src.common.config import season_id_lookup


def build_season_sample(season_codes: np.ndarray, n_total: int, rng: np.random.Generator):
    """Proportional stratified sample by season; returns index array and per-season counts."""
    n = len(season_codes)
    counts = np.bincount(season_codes, minlength=len(SEASON_ORDER)).astype(np.float64)
    quota = np.floor(n_total * counts / counts.sum()).astype(int)
    remainder = n_total - int(quota.sum())
    if remainder > 0:
        frac = n_total * counts / counts.sum() - quota
        for k in np.argsort(-frac)[:remainder]:
            quota[k] += 1
    idx_parts = []
    for k in range(len(SEASON_ORDER)):
        pool = np.where(season_codes == k)[0]
        take = min(int(quota[k]), len(pool))
        idx_parts.append(rng.choice(pool, size=take, replace=False))
    idx = np.concatenate(idx_parts)
    return idx, {SEASON_ORDER[k]: int((season_codes[idx] == k).sum()) for k in range(len(SEASON_ORDER))}


def stratified_by_label(labels: np.ndarray, n_total: int, rng: np.random.Generator):
    uniq = np.unique(labels)
    counts = np.array([(labels == u).sum() for u in uniq], dtype=np.float64)
    quota = np.floor(n_total * counts / counts.sum()).astype(int)
    rem = n_total - int(quota.sum())
    frac = n_total * counts / counts.sum() - quota
    for i in np.argsort(-frac)[:rem]:
        quota[i] += 1
    parts = []
    for u, q in zip(uniq, quota):
        pool = np.where(labels == u)[0]
        parts.append(rng.choice(pool, size=min(int(q), len(pool)), replace=False))
    idx = np.concatenate(parts)
    return idx, {str(int(u)): int((labels[idx] == u).sum()) for u in uniq}


def importance_rows(module, target, model, feature_names, sv, season_codes, seasons_to_do=None):
    """sv: (n, F) signed SHAP values. Returns table rows with mean abs/signed per season & all."""
    abs_sv = np.abs(sv)
    rows = []
    season_defs = [("all", np.ones(len(season_codes), dtype=bool))] + [
        (name, season_codes == k) for k, name in enumerate(SEASON_ORDER)
    ]
    global_rank = None
    # compute all first to get global ranks
    stats = {}
    for sname, mask in season_defs:
        if not mask.any():
            continue
        mean_abs = abs_sv[mask].mean(axis=0)
        mean_signed = sv[mask].mean(axis=0)
        order = np.argsort(-mean_abs, kind="mergesort")
        ranks = np.empty(len(mean_abs), dtype=np.int32)
        ranks[order] = np.arange(1, len(mean_abs) + 1)
        stats[sname] = {"mean_abs": mean_abs, "mean_signed": mean_signed, "rank": ranks, "n": int(mask.sum())}
    global_rank = stats["all"]["rank"] if "all" in stats else None
    for sname in ["all"] + SEASON_ORDER:
        if sname not in stats:
            continue
        st = stats[sname]
        for j, feat in enumerate(feature_names):
            rows.append(
                {
                    "module": module,
                    "target": target,
                    "model": model,
                    "season": sname,
                    "feature": feat,
                    "mean_abs_shap": round(float(st["mean_abs"][j]), 8),
                    "mean_signed_shap": round(float(st["mean_signed"][j]), 8),
                    "rank_in_season": int(st["rank"][j]),
                    "rank_global": int(global_rank[j]) if global_rank is not None else int(st["rank"][j]),
                    "n_samples": st["n"],
                }
            )
    return rows


def main() -> int:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    t0 = time.time()
    manifest = json.load(open(output_path(cfg, "features_manifest"), encoding="utf-8"))
    FEATURES = list(manifest["hourly"]["features"])
    DAILY_FEATURES = list(manifest["daily"]["features"])
    metrics_path = resolve_path(cfg, cfg["paths"]["predictions_dir"]) / "step4_metrics.json"
    reg_metrics = json.load(open(metrics_path, encoding="utf-8"))
    model_root = resolve_path(cfg, cfg["paths"]["models_dir"])
    pred_root = resolve_path(cfg, cfg["paths"]["predictions_dir"])
    tables_dir = resolve_path(cfg, cfg["paths"]["results_tables_dir"])
    ensure_dir(tables_dir)

    # ------------------------------------------------------------ test sample for hourly models
    season_lut = season_id_lookup(cfg)
    meta_test = load_meta(cfg, "test", season_lut)
    X_test = np.load(resolve_path(cfg, cfg["paths"]["interim_dir"]) / "cache" / "X_test_f32.npy", mmap_mode="r")
    y_test = load_targets(cfg, "test", PRIMARY_TARGETS)
    n_total = int(cfg["modeling"].get("shap_sample_rows", 30000))
    idx, season_counts = build_season_sample(meta_test["season_codes"], n_total, rng)
    log(f"[step7] hourly test sample: n={len(idx)} seasons={season_counts}")
    X_sample = np.ascontiguousarray(X_test[idx], dtype=np.float32)
    season_sample = meta_test["season_codes"][idx]

    rows13 = []
    winners = {}
    for target in PRIMARY_TARGETS:
        short = TARGET_SHORT[target]
        module = TARGET_MODULE[target]
        entry = reg_metrics["models"]
        rmse_xgb = entry["xgb"]["targets"][target]["test"]["overall"]["RMSE"]
        rmse_lgbm = entry["lgbm"]["targets"][target]["test"]["overall"]["RMSE"]
        winner = "xgb" if rmse_xgb <= rmse_lgbm else "lgbm"
        winners[target] = {
            "model": winner, "test_RMSE_xgb": rmse_xgb, "test_RMSE_lgbm": rmse_lgbm,
            "selected_by": "lowest test RMSE among LightGBM / XGBoost",
        }
        t1 = time.time()
        if winner == "xgb":
            import xgboost as xgb

            model_path = model_root / "step4" / f"xgb_{short}.json"
            booster = xgb.Booster(model_file=str(model_path))
            explainer = shap.TreeExplainer(booster)
            sv = explainer.shap_values(X_sample, check_additivity=False)
        else:
            import lightgbm as lgb

            model_path = model_root / "step4" / f"lgbm_{short}.txt"
            booster = lgb.Booster(model_file=str(model_path))
            explainer = shap.TreeExplainer(booster)
            sv = explainer.shap_values(X_sample, check_additivity=False)
        if isinstance(sv, list):
            sv = np.asarray(sv[0])
        sv = np.asarray(sv, dtype=np.float32)
        if sv.ndim == 3 and sv.shape[-1] == 1:
            sv = sv[..., 0]
        if sv.shape != (len(idx), len(FEATURES)):
            raise ValueError(f"unexpected SHAP shape {sv.shape} for {target}")
        rows13 += importance_rows(module, target, winner, FEATURES, sv, season_sample)
        np.savez_compressed(
            pred_root / f"shap_values_{short}.npz",
            shap_values=sv,
            X_sample=X_sample,
            season_codes=season_sample,
            y_true=y_test[target][idx].astype(np.float32),
            sample_idx=idx.astype(np.int32),
            feature_names=np.array(FEATURES, dtype=object),
            target=target,
            model=winner,
        )
        log(f"[step7] {target}: winner={winner} SHAP on {len(idx)} rows in {time.time() - t1:.1f}s; "
            f"top5(all)={[FEATURES[j] for j in np.argsort(-np.abs(sv).mean(axis=0))[:5]]}")

    # ------------------------------------------------------------ module 5 classifier SHAP
    step6_metrics_path = pred_root / "step6_metrics.json"
    cls_info = {}
    if step6_metrics_path.exists() and (model_root / "step6" / "xgb_kt_classifier.json").exists():
        import xgboost as xgb

        step6 = json.load(open(step6_metrics_path, encoding="utf-8"))
        daily = pq.read_table(
            output_path(cfg, "model_matrix_daily"),
            columns=DAILY_FEATURES + ["target_kt_class", "split", "target_date"],
        ).to_pandas()
        split_arr = daily["split"].astype(str).to_numpy()
        m_te = split_arr == "test"
        d_te = daily.loc[m_te].reset_index(drop=True)
        Xd_te = d_te[DAILY_FEATURES].to_numpy(dtype=np.float32)
        y_cls = d_te["target_kt_class"].to_numpy(dtype=np.int64)
        month = pd.DatetimeIndex(d_te["target_date"].to_numpy()).month.to_numpy(np.int8)
        season_te = season_lut[month].astype(np.int8)
        n_cls = min(20000, len(d_te))
        idx_c, cls_counts = stratified_by_label(y_cls, n_cls, rng)
        Xc = np.ascontiguousarray(Xd_te[idx_c], dtype=np.float32)
        season_c = season_te[idx_c]
        booster = xgb.Booster(model_file=str(model_root / "step6" / "xgb_kt_classifier.json"))
        explainer = shap.TreeExplainer(booster)
        svc = explainer.shap_values(Xc, check_additivity=False)
        if isinstance(svc, list):
            svc = np.stack(svc, axis=-1)
        svc = np.asarray(svc, dtype=np.float32)
        if svc.ndim == 2:
            svc = svc[..., None]
        # shap outputs either (n, F, C) or (C, n, F)
        if svc.shape[0] == 3 and svc.shape[-1] != 3:
            svc = np.transpose(svc, (1, 2, 0))
        if svc.shape[:2] != (len(idx_c), len(DAILY_FEATURES)):
            raise ValueError(f"unexpected classifier SHAP shape {svc.shape}")
        # total attribution magnitude summed over the 3 classes
        total_abs = np.abs(svc).sum(axis=2)  # (n, F)
        rows13 += importance_rows(
            "module5_risk", "target_kt_class", "xgb_classifier", DAILY_FEATURES, total_abs, season_c
        )
        # also keep per-class signed values for potential plots
        np.savez_compressed(
            pred_root / "shap_classifier.npz",
            shap_values=svc,
            X_sample=Xc,
            season_codes=season_c,
            y_true=y_cls[idx_c].astype(np.int8),
            sample_idx=idx_c.astype(np.int32),
            feature_names=np.array(DAILY_FEATURES, dtype=object),
            class_names=np.array(["Cloudy", "Partly", "Clear"], dtype=object),
        )
        cls_info = {
            "n_sample": int(len(idx_c)), "class_counts": cls_counts,
            "importance_definition": "mean over samples of sum over 3 classes of |SHAP|",
            "shap_values_shape": list(svc.shape),
        }
        log(f"[step7] classifier SHAP done on {len(idx_c)} days; importance = sum_c |SHAP|; "
            f"top5={[DAILY_FEATURES[j] for j in np.argsort(-total_abs.mean(axis=0))[:5]]}")
    else:
        log("[step7] step6 classifier not found -> skipping module 5 SHAP")

    table = pd.DataFrame(rows13)
    table["_season_order"] = table["season"].map({"all": 0, "cool": 1, "hot": 2, "rainy": 3})
    table = table.sort_values(["module", "target", "_season_order", "rank_in_season"]).drop(columns="_season_order")
    table_path = tables_dir / "13_shap_importance_by_season.csv"
    table.to_csv(table_path, index=False, encoding="utf-8-sig")

    info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "shap_version": shap.__version__,
        "sample_rows_requested": n_total,
        "hourly_sample_n": int(len(idx)),
        "season_sample_counts": season_counts,
        "winners": winners,
        "classifier_shap": cls_info,
        "table_path": str(table_path.relative_to(Path(cfg["_root"]))),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(pred_root / "step7_metrics.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    log(f"[step7] table -> {table_path} ({len(table)} rows)")
    log(f"[step7] done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
