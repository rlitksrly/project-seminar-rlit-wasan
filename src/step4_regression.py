"""Step 4 - Regression models (M1-M4 primary targets): MLR, LightGBM, XGBoost.

Models are trained on the temporal train split (2015-2024), early-stopped on
the 2025 validation split, evaluated once on the 2026 test split.
Predictions are clipped to physical bounds for every model alike.

Memory-conscious design
  * Feature matrices are cached once as float32 .npy files and opened with
    mmap (2.3 GB train matrix is never held as a second in-RAM copy).
  * MLR is fitted by streaming the Gram matrix (X'X, float64) in batches.
  * LightGBM / XGBoost train on one target at a time; the raw matrix reference
    is released right after the histogram/quantile dataset is constructed.
  * n_jobs <= 11 (config modeling.n_jobs).

Artifacts
  artifacts/models/step4/{mlr,lgbm,xgb}_{target_short}.joblib|txt|json
  artifacts/predictions/step4/{val,test}_{model}.parquet
  artifacts/predictions/step4_metrics.json
  results/tables/05_model_comparison_regression.csv
  results/tables/06_model_comparison_daylight.csv
  results/tables/07_model_comparison_by_season.csv

Run: venv/Scripts/python.exe -u -m src.step4_regression [--models mlr,lgbm,xgb]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import (
    SEASON_ORDER,
    SPLIT_ORDER,
    ensure_dir,
    ensure_parent,
    load_config,
    output_path,
    resolve_path,
    season_id_lookup,
    set_seed,
)
from src.common.io_parquet import write_table_atomic

PRIMARY_TARGETS = [
    "target_p_pv",
    "target_cloud_cover",
    "target_et0_h",
    "target_cdh_hour",
]
TARGET_SHORT = {
    "target_p_pv": "p_pv",
    "target_cloud_cover": "cloud_cover",
    "target_et0_h": "et0_h",
    "target_cdh_hour": "cdh_hour",
}
TARGET_MODULE = {
    "target_p_pv": "module1_solar",
    "target_cloud_cover": "module2_microclimate",
    "target_et0_h": "module3_agriculture",
    "target_cdh_hour": "module4_cooling",
}
MODULE_TO_TARGET = {v: k for k, v in TARGET_MODULE.items()}
BOUNDS = {
    "target_p_pv": (0.0, 1.5),
    "target_cloud_cover": (0.0, 100.0),
    "target_et0_h": (0.0, 2.0),
    "target_cdh_hour": (0.0, 25.0),
}
MODEL_ORDER = ["mlr", "lgbm", "xgb", "lstm"]
MODEL_NOTES = {
    "mlr": "OLS on 71 standardised numeric features (district_id excluded); Gram matrix solved with lstsq(rcond=1e-9)",
    "lgbm": "LightGBM regression, district_id as categorical feature, early stopping on val RMSE",
    "xgb": "XGBoost hist, district_id as numeric categorical code, early stopping on val RMSE",
    "lstm": "Multi-output LSTM (Step 5)",
}
BATCH_ROWS = 250_000


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- io
def build_feature_cache(parquet_path: Path, feature_cols: list[str], cache_path: Path) -> None:
    pf = pq.ParquetFile(parquet_path)
    n = pf.metadata.num_rows
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.parent / (cache_path.name + ".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, len(feature_cols)))
    pos = 0
    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=feature_cols, use_threads=True):
        bs = batch.num_rows
        idx = [batch.schema.get_field_index(c) for c in feature_cols]
        for j, ix in enumerate(idx):
            arr[pos : pos + bs, j] = batch.column(ix).to_numpy(zero_copy_only=False)
        pos += bs
    if pos != n:
        raise RuntimeError(f"cache row mismatch {pos} != {n}")
    arr.flush()
    del arr
    os.replace(tmp, cache_path)


def get_feature_cache(cfg: dict, split: str, feature_cols: list[str], rebuild: bool = False) -> np.ndarray:
    parquet_path = output_path(cfg, "model_matrix_hourly") / f"{split}.parquet"
    cache_dir = resolve_path(cfg, cfg["paths"]["interim_dir"]) / "cache"
    cache_path = cache_dir / f"X_{split}_f32.npy"
    pf = pq.ParquetFile(parquet_path)
    n = pf.metadata.num_rows
    need = rebuild or (not cache_path.exists())
    if not need:
        arr = np.load(cache_path, mmap_mode="r")
        if arr.shape != (n, len(feature_cols)):
            need = True
            del arr
    if need:
        t0 = time.time()
        log(f"[step4] building feature cache {cache_path.name} ({n} x {len(feature_cols)}) ...")
        build_feature_cache(parquet_path, feature_cols, cache_path)
        log(f"[step4] cache built in {time.time() - t0:.1f}s")
    return np.load(cache_path, mmap_mode="r")


def load_targets(cfg: dict, split: str, targets: list[str]) -> dict[str, np.ndarray]:
    path = output_path(cfg, "model_matrix_hourly") / f"{split}.parquet"
    tbl = pq.read_table(path, columns=targets)
    return {t: tbl[t].to_numpy(zero_copy_only=False).astype(np.float32) for t in targets}


def get_gbdt_train_cache(cfg: dict, feature_cols: list[str], stride: int):
    """Return (X_sub_mmap, n_rows) for the systematic stride subsample of train."""
    full = get_feature_cache(cfg, "train", feature_cols)
    n_full = full.shape[0]
    if stride <= 1:
        return full, n_full
    cache_dir = resolve_path(cfg, cfg["paths"]["interim_dir"]) / "cache"
    sub_path = cache_dir / f"X_train_stride{stride}_f32.npy"
    expected = len(range(0, n_full, stride))
    need = (not sub_path.exists())
    if not need:
        probe = np.load(sub_path, mmap_mode="r")
        if probe.shape != (expected, len(feature_cols)):
            need = True
        del probe
    if need:
        t0 = time.time()
        log(f"[step4] building stride-{stride} train cache ({expected} x {len(feature_cols)}) ...")
        sub = np.ascontiguousarray(full[::stride])
        tmp = cache_dir / (sub_path.name + ".tmp.npy")
        np.save(tmp, sub)
        os.replace(tmp, sub_path)
        del sub
        log(f"[step4] stride cache built in {time.time() - t0:.1f}s")
    return np.load(sub_path, mmap_mode="r"), expected


def load_meta(cfg: dict, split: str, season_lookup: np.ndarray) -> dict:
    path = output_path(cfg, "model_matrix_hourly") / f"{split}.parquet"
    tbl = pq.read_table(path, columns=["target_time", "district_id"])
    tt = tbl["target_time"].to_numpy(zero_copy_only=False).astype("datetime64[s]")
    did = tbl["district_id"].to_numpy(zero_copy_only=False).astype(np.uint16)
    month = pd.DatetimeIndex(tt).month.to_numpy(np.int8)
    season_codes = season_lookup[month].astype(np.int8)  # lookup maps month -> 0=cool,1=hot,2=rainy
    year = pd.DatetimeIndex(tt).year.to_numpy(np.int16)
    return {"target_time": tt, "district_id": did, "season_codes": season_codes, "year": year}


# ----------------------------------------------------------------------- metrics
def reg_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y64 = np.asarray(y, dtype=np.float64)
    p64 = np.asarray(p, dtype=np.float64)
    err = p64 - y64
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    sst = float(np.sum((y64 - y64.mean()) ** 2))
    sse = float(np.sum(err * err))
    r2 = float(1.0 - sse / sst) if sst > 0 else float("nan")
    return {"n": int(y64.size), "MAE": mae, "RMSE": rmse, "R2": r2}


def eval_block(y: np.ndarray, pred: np.ndarray, season_codes: np.ndarray, target: str) -> dict:
    out = {"overall": reg_metrics(y, pred)}
    by_season = {}
    for k, name in enumerate(SEASON_ORDER):
        m = season_codes == k
        if m.any():
            by_season[name] = reg_metrics(y[m], pred[m])
    out["by_season"] = by_season
    if target == "target_p_pv":
        m = y > 0.0
        d = reg_metrics(y[m], pred[m])
        d["share_of_rows_pct"] = round(100.0 * float(m.mean()), 4)
        out["daylight"] = d
    return out


def clip_pred(p: np.ndarray, target: str) -> np.ndarray:
    lo, hi = BOUNDS[target]
    return np.clip(p, lo, hi).astype(np.float32)


# --------------------------------------------------------------------------- MLR
def fit_mlr_streaming(X_train: np.ndarray, y_train: dict[str, np.ndarray], mean: np.ndarray,
                      scale: np.ndarray, targets: list[str], batch: int = 200_000):
    """Stream Gram matrix in float64: X'X (p x p) and X'y (p x K)."""
    n, p_num = X_train.shape[0], len(mean)
    p = p_num + 1
    G = np.zeros((p, p), dtype=np.float64)
    B = np.zeros((p, len(targets)), dtype=np.float64)
    mean64 = mean.astype(np.float64)
    scale64 = scale.astype(np.float64)
    for start in range(0, n, batch):
        end = min(start + batch, n)
        bs = end - start
        Xb = np.empty((bs, p), dtype=np.float64)
        Xb[:, 0] = 1.0
        raw = X_train[start:end, :p_num]
        Xb[:, 1:] = (raw.astype(np.float64) - mean64) / scale64
        G += Xb.T @ Xb
        for k, t in enumerate(targets):
            yb = y_train[t][start:end].astype(np.float64)
            B[:, k] += Xb.T @ yb
        del Xb
    cond = float(np.linalg.cond(G))
    coef = np.linalg.lstsq(G, B, rcond=1e-9)[0]  # (p, K)
    return coef, cond


def mlr_predict(X: np.ndarray, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray) -> np.ndarray:
    Xs = (X.astype(np.float32) - mean.astype(np.float32)) / scale.astype(np.float32)
    out = np.empty((X.shape[0], coef.shape[1]), dtype=np.float32)
    for k in range(coef.shape[1]):
        out[:, k] = coef[0, k] + Xs @ coef[1:, k].astype(np.float32)
    return out


# ----------------------------------------------------------------- predictions io
def write_prediction_file(path: Path, meta: dict, y_true: dict[str, np.ndarray],
                          preds: dict[str, np.ndarray], targets: list[str]) -> None:
    schema_fields = [
        ("target_time", pa.timestamp("s")),
        ("district_id", pa.uint16()),
        ("season", pa.dictionary(pa.int8(), pa.string())),
        ("year", pa.int16()),
    ]
    arrays = {
        "target_time": pa.array(meta["target_time"].astype("datetime64[s]"), type=pa.timestamp("s")),
        "district_id": pa.array(meta["district_id"], type=pa.uint16()),
        "season": pa.DictionaryArray.from_arrays(
            pa.array(meta["season_codes"], type=pa.int8()), pa.array(SEASON_ORDER, type=pa.string())
        ),
        "year": pa.array(meta["year"], type=pa.int16()),
    }
    for t in targets:
        short = TARGET_SHORT[t]
        arrays[f"y_true_{short}"] = pa.array(y_true[t], type=pa.float32())
        arrays[f"pred_{short}"] = pa.array(preds[t], type=pa.float32())
        schema_fields.append((f"y_true_{short}", pa.float32()))
        schema_fields.append((f"pred_{short}", pa.float32()))
    schema = pa.schema(schema_fields)
    table = pa.Table.from_arrays([arrays[f[0]] for f in schema_fields], schema=schema)
    write_table_atomic(table, path, metadata={"step": "step4_regression", "targets": ",".join(targets)})


def save_metrics(metrics: dict, path: Path) -> None:
    ensure_parent(path)
    tmp = path.parent / (path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def refresh_tables(metrics: dict, cfg: dict) -> None:
    tables_dir = resolve_path(cfg, cfg["paths"]["results_tables_dir"])
    ensure_dir(tables_dir)
    rows05, rows06, rows07 = [], [], []
    for model in MODEL_ORDER:
        if model not in metrics.get("models", {}):
            continue
        for target in PRIMARY_TARGETS:
            entry = metrics["models"][model]["targets"].get(target)
            if not entry:
                continue
            module = TARGET_MODULE[target]
            for split in ("val", "test"):
                blk = entry.get(split)
                if not blk:
                    continue
                ov = blk["overall"]
                rows05.append(
                    {
                        "module": module,
                        "target": target,
                        "model": model,
                        "split": split,
                        "n": ov["n"],
                        "MAE": round(ov["MAE"], 6),
                        "RMSE": round(ov["RMSE"], 6),
                        "R2": round(ov["R2"], 6),
                        "train_seconds": round(float(entry.get("train_seconds", float("nan"))), 2),
                        "predict_seconds": round(float(entry.get("predict_seconds", float("nan"))), 2),
                        "best_iteration": entry.get("best_iteration"),
                        "n_features": entry.get("n_features"),
                        "notes": entry.get("notes", MODEL_NOTES.get(model, "")),
                    }
                )
                for season, sb in blk.get("by_season", {}).items():
                    rows07.append(
                        {
                            "module": module,
                            "target": target,
                            "model": model,
                            "season": season,
                            "split": split,
                            "n": sb["n"],
                            "MAE": round(sb["MAE"], 6),
                            "RMSE": round(sb["RMSE"], 6),
                            "R2": round(sb["R2"], 6),
                            "notes": entry.get("notes", MODEL_NOTES.get(model, "")),
                        }
                    )
                if target == "target_p_pv":
                    rows06.append(
                        {
                            "module": module,
                            "target": target,
                            "model": model,
                            "subset": "all",
                            "split": split,
                            "n": ov["n"],
                            "share_pct": 100.0,
                            "MAE": round(ov["MAE"], 6),
                            "RMSE": round(ov["RMSE"], 6),
                            "R2": round(ov["R2"], 6),
                            "notes": "all rows",
                        }
                    )
                    if "daylight" in blk:
                        dl = blk["daylight"]
                        rows06.append(
                            {
                                "module": module,
                                "target": target,
                                "model": model,
                                "subset": "daylight",
                                "split": split,
                                "n": dl["n"],
                                "share_pct": round(dl["share_of_rows_pct"], 2),
                                "MAE": round(dl["MAE"], 6),
                                "RMSE": round(dl["RMSE"], 6),
                                "R2": round(dl["R2"], 6),
                                "notes": "target_p_pv > 0 (sun-up hours with PV output)",
                            }
                        )
    pd.DataFrame(
        rows05,
        columns=["module", "target", "model", "split", "n", "MAE", "RMSE", "R2", "train_seconds",
                 "predict_seconds", "best_iteration", "n_features", "notes"],
    ).to_csv(tables_dir / "05_model_comparison_regression.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        rows06,
        columns=["module", "target", "model", "subset", "split", "n", "share_pct", "MAE", "RMSE", "R2", "notes"],
    ).to_csv(tables_dir / "06_model_comparison_daylight.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        rows07,
        columns=["module", "target", "model", "season", "split", "n", "MAE", "RMSE", "R2", "notes"],
    ).to_csv(tables_dir / "07_model_comparison_by_season.csv", index=False, encoding="utf-8-sig")


# --------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="mlr,lgbm,xgb")
    parser.add_argument("--targets", default="all",
                        help="'all' or comma list of modules (module1_solar,...) / target columns")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--lgbm-rounds", type=int, default=None)
    parser.add_argument("--xgb-rounds", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    t_all = time.time()
    seed = int(cfg["modeling"]["seed"])
    n_jobs = min(int(cfg["modeling"]["n_jobs"]), 11)
    warm_rounds_lgbm = int(args.lgbm_rounds or cfg["modeling"]["lgbm_max_rounds"])
    warm_rounds_xgb = int(args.xgb_rounds or cfg["modeling"]["xgb_max_rounds"])

    manifest = json.load(open(output_path(cfg, "features_manifest"), encoding="utf-8"))
    n_train_total = int(manifest["hourly"]["rows"]["train"])
    FEATURES = list(manifest["hourly"]["features"])
    NUMERIC = list(manifest["hourly"]["numeric_features"])
    assert FEATURES[-1] == "district_id" and len(FEATURES) == 72 and len(NUMERIC) == 71
    scaler = joblib.load(output_path(cfg, "scaler"))
    if list(scaler.feature_names_in_) != NUMERIC:
        raise ValueError("scaler feature order does not match manifest numeric_features")
    mean = np.asarray(scaler.mean_, dtype=np.float64)
    scale = np.asarray(scaler.scale_, dtype=np.float64)

    if args.targets == "all":
        targets = list(PRIMARY_TARGETS)
    else:
        targets = []
        for x in args.targets.split(","):
            x = x.strip()
            if x in MODULE_TO_TARGET:
                targets.append(MODULE_TO_TARGET[x])
            elif x in PRIMARY_TARGETS:
                targets.append(x)
            else:
                raise ValueError(f"unknown target/module: {x}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    log(f"[step4] targets={targets}")
    log(f"[step4] models={models} n_jobs={n_jobs} lgbm_rounds={warm_rounds_lgbm} xgb_rounds={warm_rounds_xgb}")

    pred_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["predictions_dir"]) / "step4")
    model_dir = ensure_dir(resolve_path(cfg, cfg["paths"]["models_dir"]) / "step4")
    metrics_path = resolve_path(cfg, cfg["paths"]["predictions_dir"]) / "step4_metrics.json"
    if metrics_path.exists():
        metrics = json.load(open(metrics_path, encoding="utf-8"))
    else:
        metrics = {"created_at": datetime.now().isoformat(timespec="seconds"), "models": {}}
    metrics.setdefault("models", {})
    metrics["config"] = {
        "seed": seed, "n_jobs": n_jobs, "horizon_hours": manifest["horizon_hours"],
        "split": manifest["split"], "features": len(FEATURES),
        "bounds": BOUNDS,
    }

    season_lut = season_id_lookup(cfg)
    log("[step4] loading validation/test feature cache (mmap) + targets + meta ...")
    X_val = get_feature_cache(cfg, "val", FEATURES)
    X_test = get_feature_cache(cfg, "test", FEATURES)
    y_val_all = load_targets(cfg, "val", PRIMARY_TARGETS)
    y_test_all = load_targets(cfg, "test", PRIMARY_TARGETS)
    meta_val = load_meta(cfg, "val", season_lut)
    meta_test = load_meta(cfg, "test", season_lut)

    # an xgb DMatrix for val/test is built lazily inside the xgb section
    for model in models:
        if model not in ("mlr", "lgbm", "xgb"):
            log(f"[step4] skip unknown model {model}")
            continue
        # resume: skip a model only if every selected target already has val+test metrics
        existing = metrics["models"].get(model, {}).get("targets", {})
        have = all(all(k in existing.get(t, {}) for k in ("val", "test")) for t in targets)
        pred_files_exist = all((pred_dir / f"{s}_{model}.parquet").exists() for s in ("val", "test"))
        if have and pred_files_exist and not args.force:
            log(f"[step4] {model}: already complete for selected targets -> skipping (use --force to rerun)")
            continue

        preds_val: dict[str, np.ndarray] = {}
        preds_test: dict[str, np.ndarray] = {}
        mm = metrics["models"].setdefault(model, {"targets": {}})

        # ------------------------------------------------------------------ MLR
        if model == "mlr":
            log("[step4] MLR: streaming Gram matrix over train (float64 accumulation) ...")
            t0 = time.time()
            X_train = get_feature_cache(cfg, "train", FEATURES)
            y_train = load_targets(cfg, "train", PRIMARY_TARGETS)
            coef, cond = fit_mlr_streaming(X_train, y_train, mean, scale, targets)
            train_seconds = time.time() - t0
            del y_train
            gc.collect()
            t0 = time.time()
            pv = mlr_predict(X_val[:, : len(NUMERIC)], mean, scale, coef)
            pt = mlr_predict(X_test[:, : len(NUMERIC)], mean, scale, coef)
            predict_seconds = time.time() - t0
            for k, target in enumerate(targets):
                short = TARGET_SHORT[target]
                pred_val = clip_pred(pv[:, k], target)
                pred_test = clip_pred(pt[:, k], target)
                preds_val[target] = pred_val
                preds_test[target] = pred_test
                mm["targets"][target] = {
                    "val": eval_block(y_val_all[target], pred_val, meta_val["season_codes"], target),
                    "test": eval_block(y_test_all[target], pred_test, meta_test["season_codes"], target),
                    "train_seconds": round(train_seconds, 2),
                    "predict_seconds": round(predict_seconds, 2),
                    "best_iteration": None,
                    "n_features": len(NUMERIC),
                    "condition_number_gram": cond,
                    "model_path": str((model_dir / f"mlr_{short}.joblib").relative_to(Path(cfg["_root"]))),
                    "notes": MODEL_NOTES["mlr"],
                }
                joblib.dump(
                    {
                        "model": "mlr",
                        "target": target,
                        "feature_names": NUMERIC,
                        "mean": mean,
                        "scale": scale,
                        "coef": coef[:, k],
                        "note": MODEL_NOTES["mlr"],
                    },
                    model_dir / f"mlr_{short}.joblib",
                )
                log(f"[step4] MLR {target}: val RMSE={mm['targets'][target]['val']['overall']['RMSE']:.4f} "
                    f"test RMSE={mm['targets'][target]['test']['overall']['RMSE']:.4f} "
                    f"R2={mm['targets'][target]['test']['overall']['R2']:.4f}")
            del pv, pt, X_train
            gc.collect()

        # ------------------------------------------------------------- LightGBM
        elif model == "lgbm":
            import lightgbm as lgb

            stride = int(cfg["modeling"].get("gbdt_train_stride", 5))
            params = {
                "objective": "regression",
                "metric": "rmse",
                "learning_rate": float(cfg["modeling"].get("lgbm_learning_rate", 0.1)),
                "num_leaves": int(cfg["modeling"].get("lgbm_num_leaves", 31)),
                "min_data_in_leaf": int(cfg["modeling"].get("lgbm_min_data_in_leaf", 100)),
                "feature_fraction": float(cfg["modeling"].get("lgbm_feature_fraction", 0.85)),
                "bagging_fraction": float(cfg["modeling"].get("lgbm_bagging_fraction", 0.8)),
                "bagging_freq": 1,
                "lambda_l2": float(cfg["modeling"].get("lgbm_lambda_l2", 1.0)),
                "max_bin": int(cfg["modeling"].get("lgbm_max_bin", 127)),
                "num_threads": n_jobs,
                "seed": seed,
                "feature_fraction_seed": seed + 1,
                "bagging_seed": seed + 2,
                "verbose": -1,
            }
            early = int(cfg["modeling"]["lgbm_early_stopping"])
            cat_idx = [FEATURES.index("district_id")]
            log(f"[step4] LightGBM params: {params} rounds={warm_rounds_lgbm} early={early} stride={stride}")
            for target in targets:
                log(f"[step4] LightGBM {target}: loading train cache + target ...")
                t0 = time.time()
                X_train, n_train_used = get_gbdt_train_cache(cfg, FEATURES, stride)
                y_full = load_targets(cfg, "train", [target])[target]
                y_train = np.ascontiguousarray(y_full[::stride]) if stride > 1 else y_full
                if stride > 1:
                    del y_full
                y_val = y_val_all[target]
                dtrain = lgb.Dataset(
                    X_train, label=y_train, feature_name=FEATURES, categorical_feature=cat_idx,
                    free_raw_data=True, params={"num_threads": n_jobs, "verbose": -1, "max_bin": params["max_bin"]},
                )
                dtrain.construct()
                dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, categorical_feature=cat_idx,
                                   free_raw_data=True)
                dval.construct()
                del X_train, y_train, y_val
                gc.collect()
                log(f"[step4] LightGBM {target}: dataset constructed in {time.time() - t0:.1f}s; training ...")
                t1 = time.time()
                booster = lgb.train(
                    params, dtrain, num_boost_round=warm_rounds_lgbm, valid_sets=[dval],
                    valid_names=["val"],
                    callbacks=[lgb.early_stopping(early, verbose=False), lgb.log_evaluation(50)],
                )
                train_seconds = time.time() - t1 + (t1 - t0)  # construct + boost
                best_iter = int(booster.best_iteration) if booster.best_iteration else int(booster.current_iteration())
                t2 = time.time()
                pv = booster.predict(X_val, num_iteration=best_iter)
                pt = booster.predict(X_test, num_iteration=best_iter)
                predict_seconds = time.time() - t2
                booster.save_model(str(model_dir / f"lgbm_{TARGET_SHORT[target]}.txt"))
                pred_val = clip_pred(pv, target)
                pred_test = clip_pred(pt, target)
                preds_val[target] = pred_val
                preds_test[target] = pred_test
                note = MODEL_NOTES["lgbm"]
                if stride > 1:
                    note += (f"; trained on 1-in-{stride} systematic hourly subsample "
                             f"({n_train_used:,} of {n_train_total:,} rows); full val/test evaluation")
                mm["targets"][target] = {
                    "val": eval_block(y_val_all[target], pred_val, meta_val["season_codes"], target),
                    "test": eval_block(y_test_all[target], pred_test, meta_test["season_codes"], target),
                    "train_seconds": round(train_seconds, 2),
                    "predict_seconds": round(predict_seconds, 2),
                    "best_iteration": best_iter,
                    "n_features": len(FEATURES),
                    "train_rows_used": n_train_used,
                    "train_rows_total": n_train_total,
                    "train_stride": stride,
                    "model_path": str((model_dir / f"lgbm_{TARGET_SHORT[target]}.txt").relative_to(Path(cfg["_root"]))),
                    "params": params,
                    "notes": note,
                }
                log(f"[step4] LightGBM {target}: best_iter={best_iter} train={train_seconds:.1f}s "
                    f"val RMSE={mm['targets'][target]['val']['overall']['RMSE']:.4f} "
                    f"test RMSE={mm['targets'][target]['test']['overall']['RMSE']:.4f} "
                    f"R2={mm['targets'][target]['test']['overall']['R2']:.4f}")
                del booster, dtrain, dval, pv, pt
                gc.collect()

        # --------------------------------------------------------------- XGBoost
        elif model == "xgb":
            import xgboost as xgb

            stride = int(cfg["modeling"].get("gbdt_train_stride", 5))
            params = {
                "tree_method": "hist",
                "max_depth": int(cfg["modeling"].get("xgb_max_depth", 6)),
                "eta": float(cfg["modeling"].get("xgb_eta", 0.1)),
                "subsample": float(cfg["modeling"].get("xgb_subsample", 0.8)),
                "colsample_bytree": float(cfg["modeling"].get("xgb_colsample_bytree", 0.85)),
                "min_child_weight": int(cfg["modeling"].get("xgb_min_child_weight", 20)),
                "reg_lambda": float(cfg["modeling"].get("xgb_reg_lambda", 1.0)),
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
                "nthread": n_jobs,
                "seed": seed,
            }
            max_bin = int(cfg["modeling"].get("xgb_max_bin", 128))
            params["max_bin"] = max_bin
            early = int(cfg["modeling"]["xgb_early_stopping"])
            log(f"[step4] XGBoost params: {params} max_bin={max_bin} rounds={warm_rounds_xgb} early={early} stride={stride}")
            dval_pred = xgb.DMatrix(X_val, feature_names=FEATURES, nthread=n_jobs)
            dtest_pred = xgb.DMatrix(X_test, feature_names=FEATURES, nthread=n_jobs)
            for target in targets:
                log(f"[step4] XGBoost {target}: loading train cache + target ...")
                t0 = time.time()
                X_train, n_train_used = get_gbdt_train_cache(cfg, FEATURES, stride)
                y_full = load_targets(cfg, "train", [target])[target]
                y_train = np.ascontiguousarray(y_full[::stride]) if stride > 1 else y_full
                if stride > 1:
                    del y_full
                dtrain = xgb.QuantileDMatrix(
                    X_train, label=y_train, feature_names=FEATURES, nthread=n_jobs, max_bin=max_bin
                )
                dval = xgb.QuantileDMatrix(
                    X_val, label=y_val_all[target], ref=dtrain, feature_names=FEATURES, nthread=n_jobs,
                    max_bin=max_bin,
                )
                del X_train, y_train
                gc.collect()
                log(f"[step4] XGBoost {target}: quantile matrices built in {time.time() - t0:.1f}s; training ...")
                t1 = time.time()
                booster = xgb.train(
                    params, dtrain, num_boost_round=warm_rounds_xgb, evals=[(dval, "val")],
                    early_stopping_rounds=early, verbose_eval=50,
                )
                train_seconds = time.time() - t1 + (t1 - t0)
                best_iter = int(booster.best_iteration)
                t2 = time.time()
                pv = booster.predict(dval_pred, iteration_range=(0, best_iter + 1))
                pt = booster.predict(dtest_pred, iteration_range=(0, best_iter + 1))
                predict_seconds = time.time() - t2
                booster.save_model(str(model_dir / f"xgb_{TARGET_SHORT[target]}.json"))
                pred_val = clip_pred(pv, target)
                pred_test = clip_pred(pt, target)
                preds_val[target] = pred_val
                preds_test[target] = pred_test
                note = MODEL_NOTES["xgb"]
                if stride > 1:
                    note += (f"; trained on 1-in-{stride} systematic hourly subsample "
                             f"({n_train_used:,} of {n_train_total:,} rows); full val/test evaluation")
                mm["targets"][target] = {
                    "val": eval_block(y_val_all[target], pred_val, meta_val["season_codes"], target),
                    "test": eval_block(y_test_all[target], pred_test, meta_test["season_codes"], target),
                    "train_seconds": round(train_seconds, 2),
                    "predict_seconds": round(predict_seconds, 2),
                    "best_iteration": best_iter,
                    "n_features": len(FEATURES),
                    "train_rows_used": n_train_used,
                    "train_rows_total": n_train_total,
                    "train_stride": stride,
                    "model_path": str((model_dir / f"xgb_{TARGET_SHORT[target]}.json").relative_to(Path(cfg["_root"]))),
                    "params": {**params, "max_bin": max_bin},
                    "notes": note,
                }
                log(f"[step4] XGBoost {target}: best_iter={best_iter} train={train_seconds:.1f}s "
                    f"val RMSE={mm['targets'][target]['val']['overall']['RMSE']:.4f} "
                    f"test RMSE={mm['targets'][target]['test']['overall']['RMSE']:.4f} "
                    f"R2={mm['targets'][target]['test']['overall']['R2']:.4f}")
                del booster, dtrain, dval, pv, pt
                gc.collect()
            del dval_pred, dtest_pred
            gc.collect()

        # ------------------------------------------------------------- persist
        done_targets = [t for t in targets if t in preds_val and t in preds_test]
        if done_targets:
            suffix = "" if len(done_targets) == len(PRIMARY_TARGETS) else "_partial"
            write_prediction_file(pred_dir / f"val_{model}{suffix}.parquet", meta_val, y_val_all, preds_val, done_targets)
            write_prediction_file(pred_dir / f"test_{model}{suffix}.parquet", meta_test, y_test_all, preds_test, done_targets)
        metrics["updated_at"] = datetime.now().isoformat(timespec="seconds")
        save_metrics(metrics, metrics_path)
        refresh_tables(metrics, cfg)
        log(f"[step4] {model}: predictions + metrics + tables saved")
        del preds_val, preds_test
        gc.collect()

    metrics["updated_at"] = datetime.now().isoformat(timespec="seconds")
    save_metrics(metrics, metrics_path)
    refresh_tables(metrics, cfg)
    log(f"[step4] all done in {time.time() - t_all:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
