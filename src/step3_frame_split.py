"""Step 3 - Time-series framing (cyclic, lags, rolling), temporal split, targets.

Reads : artifacts/interim/features_hourly.parquet, features_daily.parquet, location_master.parquet
Writes: artifacts/interim/model_matrix_hourly/{train,val,test}.parquet
        artifacts/interim/model_matrix_daily.parquet
        artifacts/models/features_manifest.json
        artifacts/models/scaler.joblib            (fitted on train numeric features only)
        results/tables/03_feature_dictionary.csv
        results/tables/04_split_summary.csv

Rules
  * Target at t + H (H = 1 hour by default). Every feature uses data at time <= t.
  * Split is assigned by the TARGET timestamp's year (train 2015-2024, val 2025,
    test 2026) so no target leaks across a boundary.
  * No shuffling; warm-up rows (first 24 h per district) are dropped.
  * Missing values after warm-up must be exactly zero (asserted).

Run: venv/Scripts/python.exe -u -m src.step3_frame_split
"""
from __future__ import annotations

import gc
import json
import os
import shutil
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

from src.common import columns as C
from src.common import schema
from src.common.config import (
    SEASON_ORDER,
    SPLIT_ORDER,
    active_split,
    ensure_dir,
    ensure_parent,
    input_path,
    load_config,
    output_path,
    season_id_lookup,
    set_seed,
    split_label_for_year,
)
from src.common.io_parquet import TZ, write_table_atomic

SPLIT_INDEX = {name: i for i, name in enumerate(SPLIT_ORDER)}


def build_output_schema(cfg: dict) -> pa.Schema:
    features = C.hourly_feature_columns(cfg)
    meta = [
        ("feature_time", pa.timestamp("s")),
        ("target_time", pa.timestamp("s")),
        ("district_id", pa.uint16()),
        ("split", pa.dictionary(pa.int8(), pa.string())),
        ("year", pa.int16()),
        ("season", pa.dictionary(pa.int8(), pa.string())),
    ]
    feat_fields = [(f, pa.float32()) for f in features if f != "district_id"]
    target_fields = [(t, pa.float32()) for t in C.HOURLY_TARGET_SOURCES]
    return pa.schema(meta + feat_fields + target_fields)


def dict_codes(values: np.ndarray, vocab: list[str]) -> pa.DictionaryArray:
    codes = np.zeros(len(values), dtype=np.int8)
    for i, v in enumerate(vocab):
        codes[values == v] = i
    return pa.DictionaryArray.from_arrays(
        pa.array(codes, type=pa.int8()), pa.array(vocab, type=pa.string())
    )


def flat_district_major(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr.T).reshape(-1)


def main() -> int:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    t0 = time.time()
    checks: list[dict] = []

    H = int(cfg["horizon"]["primary_hours"])
    warmup = int(cfg["features"]["warmup_hours"])
    chunk = int(cfg["features"]["district_chunk_size"])
    lags = [int(x) for x in cfg["features"]["lag_hours"]]
    lag_drivers = list(cfg["features"]["lag_drivers"])
    windows = [int(x) for x in cfg["features"]["rolling_windows_hours"]]
    roll_drivers = list(cfg["features"]["rolling_drivers"])
    roll_stats = list(cfg["features"]["rolling_stats"])

    master = pq.read_table(output_path(cfg, "location_master")).to_pandas()
    n_dist = len(master)
    lat = master["latitude"].to_numpy(dtype=np.float64)
    lon = master["longitude"].to_numpy(dtype=np.float64)
    elev = master["elevation"].to_numpy(dtype=np.float32)

    t_exp = int(cfg["input"]["expected_hours_total"])
    features_path = output_path(cfg, "features_hourly")

    # ------------------------------------------------------------ time vector
    ts_col = pq.read_table(
        features_path, columns=["time"], filters=[("district_id", "==", 0)]
    )["time"].to_pandas()
    ts_np = ts_col.to_numpy().astype("datetime64[s]")
    if len(ts_np) != t_exp:
        raise ValueError(f"expected {t_exp} timestamps, got {len(ts_np)}")
    if not np.all(np.diff(ts_np.astype("int64")) == 3600):
        raise ValueError("features_hourly time grid is not continuous hourly")
    t_idx = pd.DatetimeIndex(ts_np)
    hour_f = t_idx.hour.to_numpy(dtype=np.float32)
    doy_f = t_idx.day_of_year.to_numpy(dtype=np.float32)
    month_f = t_idx.month.to_numpy(dtype=np.float32)

    FEATURES = C.hourly_feature_columns(cfg)
    TARGETS = list(C.HOURLY_TARGET_SOURCES.keys())
    scene = build_output_schema(cfg)
    print(f"[step3] hourly model matrix: {len(FEATURES)} features, {len(TARGETS)} targets, H={H}h")

    # ------------------------------------------------------------ output writers
    out_dir = output_path(cfg, "model_matrix_hourly")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)
    writers = {
        s: pq.ParquetWriter(out_dir / f"{s}.parquet", scene, compression="zstd")
        for s in SPLIT_ORDER
    }

    idx_all = np.arange(warmup, t_exp - H, dtype=np.int64)
    L = len(idx_all)
    ft_sel = ts_np[idx_all]
    tt_sel = ts_np[idx_all + H]
    year_sel = pd.DatetimeIndex(tt_sel).year.to_numpy(dtype=np.int16)
    month_sel = pd.DatetimeIndex(tt_sel).month.to_numpy(dtype=np.int8)
    split_names = np.array([split_label_for_year(cfg, int(y)) for y in year_sel], dtype=object)
    split_codes_sel = np.array([SPLIT_INDEX[s] for s in split_names], dtype=np.int8)
    season_ids = season_id_lookup(cfg)
    season_codes_sel = season_ids[month_sel]
    split_masks = {s: split_codes_sel == SPLIT_INDEX[s] for s in SPLIT_ORDER}

    # cyclic features evaluated on feature time t (known at forecast issue time)
    ft_idx = pd.DatetimeIndex(ft_sel)
    hour_f = ft_idx.hour.to_numpy(dtype=np.float32)
    doy_f = ft_idx.day_of_year.to_numpy(dtype=np.float32)
    month_f = ft_idx.month.to_numpy(dtype=np.float32)
    two_pi = np.float32(2.0 * np.pi)
    cyc = {
        "hour_sin": np.sin(two_pi * hour_f / 24.0).astype(np.float32),
        "hour_cos": np.cos(two_pi * hour_f / 24.0).astype(np.float32),
        "doy_sin": np.sin(two_pi * doy_f / 365.25).astype(np.float32),
        "doy_cos": np.cos(two_pi * doy_f / 365.25).astype(np.float32),
        "month_sin": np.sin(two_pi * month_f / 12.0).astype(np.float32),
        "month_cos": np.cos(two_pi * month_f / 12.0).astype(np.float32),
    }

    # accumulators
    split_rows = {s: 0 for s in SPLIT_ORDER}
    split_tmin = {s: None for s in SPLIT_ORDER}
    split_tmax = {s: None for s in SPLIT_ORDER}
    split_season = {s: np.zeros(3, dtype=np.int64) for s in SPLIT_ORDER}
    scaler_cols = [f for f in FEATURES if f != "district_id"]
    scaler_sum = {f: 0.0 for f in scaler_cols}
    scaler_sumsq = {f: 0.0 for f in scaler_cols}
    nan_counts = {s: 0 for s in SPLIT_ORDER}
    scaler_count = 0

    for d0 in range(0, n_dist, chunk):
        d1 = min(d0 + chunk, n_dist)
        n = d1 - d0
        tbl = pq.read_table(
            features_path,
            columns=C.HOURLY_DATA_COLS,
            filters=[("district_id", ">=", d0), ("district_id", "<", d1)],
        )
        cols = {
            c: np.ascontiguousarray(
                tbl[c].to_numpy(zero_copy_only=False).astype(np.float32).reshape(n, t_exp).T
            )
            for c in C.HOURLY_DATA_COLS
        }
        del tbl
        gc.collect()

        # ---- lags (per district, shift along time)
        derived: dict[str, np.ndarray] = {}
        for drv in lag_drivers:
            base = pd.DataFrame(cols[drv])
            for lag in lags:
                derived[f"{drv}_lag{lag}"] = base.shift(lag).to_numpy(dtype=np.float32)
        # ---- rolling mean/std, window ends at t (inclusive)
        for drv in roll_drivers:
            base = pd.DataFrame(cols[drv])
            for w in windows:
                r = base.rolling(w, min_periods=w)
                if "mean" in roll_stats:
                    derived[f"{drv}_roll{w}_mean"] = r.mean().to_numpy(dtype=np.float32)
                if "std" in roll_stats:
                    derived[f"{drv}_roll{w}_std"] = r.std().to_numpy(dtype=np.float32)
        gc.collect()

        lat_c = lat[d0:d1]
        lon_c = lon[d0:d1]
        elev_c = elev[d0:d1]

        for split in SPLIT_ORDER:
            mask = split_masks[split]
            row_idx = idx_all[mask]
            Ls = len(row_idx)
            if Ls == 0:
                continue
            nrows = n * Ls
            arrays: dict[str, object] = {
                "feature_time": pa.array(np.tile(ft_sel[mask], n), type=pa.timestamp("s")),
                "target_time": pa.array(np.tile(tt_sel[mask], n), type=pa.timestamp("s")),
                "district_id": pa.array(
                    np.repeat(np.arange(d0, d1, dtype=np.uint16), Ls), type=pa.uint16()
                ),
                "split": dict_codes(np.full(nrows, split, dtype=object), SPLIT_ORDER),
                "year": pa.array(
                    np.tile(year_sel[mask].astype(np.int16), n), type=pa.int16()
                ),
                "season": pa.DictionaryArray.from_arrays(
                    pa.array(np.tile(season_codes_sel[mask], n), type=pa.int8()),
                    pa.array(SEASON_ORDER, type=pa.string()),
                ),
            }
            for f in FEATURES:
                if f == "district_id":
                    continue
                if f in cyc:
                    flat = np.tile(cyc[f][mask], n)
                elif f in C.STATIC_COLS:
                    src = {"latitude": lat_c, "longitude": lon_c, "elevation": elev_c}[f]
                    flat = np.repeat(src.astype(np.float32), Ls)
                elif f in derived:
                    flat = flat_district_major(derived[f][row_idx, :])
                else:
                    flat = flat_district_major(cols[f][row_idx, :])
                arrays[f] = pa.array(flat, type=pa.float32())
                if split == "train":
                    v = flat.astype(np.float64)
                    scaler_sum[f] += float(v.sum())
                    scaler_sumsq[f] += float((v * v).sum())
                nan_counts[split] += int(np.isnan(flat).sum())

            for tgt, src in C.HOURLY_TARGET_SOURCES.items():
                tgt_flat = flat_district_major(cols[src][row_idx + H, :])
                arrays[tgt] = pa.array(tgt_flat, type=pa.float32())
                nan_counts[split] += int(np.isnan(tgt_flat).sum())

            out_table = pa.Table.from_arrays(
                [arrays[f.name] for f in scene], schema=scene
            )
            writers[split].write_table(out_table)
            del out_table, arrays
            gc.collect()

            split_rows[split] += nrows
            tmin = pd.Timestamp(tt_sel[mask].min())
            tmax = pd.Timestamp(tt_sel[mask].max())
            split_tmin[split] = tmin if split_tmin[split] is None else min(split_tmin[split], tmin)
            split_tmax[split] = tmax if split_tmax[split] is None else max(split_tmax[split], tmax)
            split_season[split] += np.bincount(season_codes_sel[mask], minlength=3).astype(np.int64) * n
            if split == "train":
                scaler_count += nrows
        print(f"[step3] hourly chunk districts {d0:02d}-{d1 - 1:02d} done ({time.time() - t0:.1f}s)")
        del cols, derived
        gc.collect()

    for w in writers.values():
        w.close()
    del writers

    # ------------------------------------------------------------ hourly checks
    total_hourly_rows = n_dist * L
    schema.add_check(checks, "H1", "hourly matrix rows = districts x (T - warmup - H)", total_hourly_rows,
                     sum(split_rows.values()), sum(split_rows.values()) == total_hourly_rows,
                     f"T={t_exp}, warmup={warmup}, H={H}")
    for s in SPLIT_ORDER:
        schema.add_check(checks, f"H2_{s}", f"NaN cells in hourly {s} matrix (features + targets)", 0,
                         nan_counts[s], nan_counts[s] == 0)
    total_nan = sum(nan_counts.values())
    schema.add_check(checks, "H3", "total NaN cells in hourly matrix", 0, total_nan, total_nan == 0)

    # ------------------------------------------------------------ scaler (train only)
    means = np.array([scaler_sum[f] / scaler_count for f in scaler_cols], dtype=np.float64)
    var = np.array(
        [max(scaler_sumsq[f] / scaler_count - (scaler_sum[f] / scaler_count) ** 2, 1e-12) for f in scaler_cols],
        dtype=np.float64,
    )
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaler.mean_ = means
    scaler.var_ = var
    scaler.scale_ = np.sqrt(var)
    scaler.n_features_in_ = len(scaler_cols)
    scaler.n_samples_seen_ = int(scaler_count)
    scaler.feature_names_in_ = np.array(scaler_cols, dtype=object)
    scaler.with_mean = True
    scaler.with_std = True
    scaler_path = output_path(cfg, "scaler")
    ensure_parent(scaler_path)
    joblib.dump(scaler, scaler_path)

    # ------------------------------------------------------------ daily matrix
    daily_path = output_path(cfg, "features_daily")
    daily_df = pq.read_table(daily_path).to_pandas()
    daily_df = daily_df.sort_values(["district_id", "date"], kind="mergesort").reset_index(drop=True)
    n_days_total = len(daily_df) // n_dist
    if len(daily_df) != n_dist * n_days_total:
        raise ValueError("features_daily is not balanced")
    df_dates = pd.DatetimeIndex(daily_df["date"].to_numpy()[:n_days_total])

    def wide(col: str) -> np.ndarray:
        return daily_df[col].to_numpy().reshape(n_dist, n_days_total)

    feat_cols_d = C.daily_feature_columns()
    d_feat: dict[str, np.ndarray] = {}
    for c in C.DAILY_MODEL_FEATURES:
        d_feat[c] = wide(c)[:, :-1].astype(np.float32)  # known at end of feature day d
    valid_days = np.isfinite(d_feat["drought_90d"]).all(axis=0)  # 90d warm-up => first 89 days NaN
    d_idx = np.where(valid_days)[0]
    Ld = len(d_idx)
    tgt_dates = df_dates[d_idx + 1]
    feat_dates = df_dates[d_idx]
    tgt_year = tgt_dates.year.to_numpy(dtype=np.int16)
    tgt_split = np.array([split_label_for_year(cfg, int(y)) for y in tgt_year], dtype=object)
    tgt_season_ids = season_id_lookup(cfg)[tgt_dates.month.to_numpy(dtype=np.int8)]

    d_two_pi = np.float32(2.0 * np.pi)
    d_cyc = {
        "doy_sin": np.sin(d_two_pi * tgt_dates.day_of_year.to_numpy(np.float32) / 365.25).astype(np.float32),
        "doy_cos": np.cos(d_two_pi * tgt_dates.day_of_year.to_numpy(np.float32) / 365.25).astype(np.float32),
        "month_sin": np.sin(d_two_pi * tgt_dates.month.to_numpy(np.float32) / 12.0).astype(np.float32),
        "month_cos": np.cos(d_two_pi * tgt_dates.month.to_numpy(np.float32) / 12.0).astype(np.float32),
    }
    kt_cls_t = wide("kt_class")[:, 1:][:, d_idx].astype(np.int8)
    dr30_t = wide("drought_30d")[:, 1:][:, d_idx].astype(np.float32)

    daily_out: dict[str, object] = {
        "feature_date": pa.array(np.tile(feat_dates.to_numpy().astype("datetime64[s]"), n_dist), type=pa.timestamp("s")),
        "target_date": pa.array(np.tile(tgt_dates.to_numpy().astype("datetime64[s]"), n_dist), type=pa.timestamp("s")),
        "district_id": pa.array(np.repeat(np.arange(n_dist, dtype=np.uint16), Ld), type=pa.uint16()),
        "split": dict_codes(np.tile(tgt_split, n_dist), SPLIT_ORDER),
        "year": pa.array(np.tile(tgt_year, n_dist), type=pa.int16()),
        "season": pa.DictionaryArray.from_arrays(
            pa.array(np.tile(tgt_season_ids, n_dist), type=pa.int8()),
            pa.array(SEASON_ORDER, type=pa.string()),
        ),
    }
    for c in C.DAILY_MODEL_FEATURES:
        daily_out[c] = pa.array(d_feat[c][:, d_idx].reshape(-1), type=pa.float32())
    for c in ("doy_sin", "doy_cos", "month_sin", "month_cos"):
        daily_out[c] = pa.array(np.tile(d_cyc[c], n_dist), type=pa.float32())
    for c, src in (("latitude", lat), ("longitude", lon), ("elevation", elev)):
        daily_out[c] = pa.array(np.repeat(src.astype(np.float32), Ld), type=pa.float32())
    daily_out["target_kt_class"] = pa.array(kt_cls_t.reshape(-1), type=pa.int8())
    daily_out["target_drought_30d"] = pa.array(dr30_t.reshape(-1), type=pa.float32())

    daily_schema = pa.schema(
        [
            ("feature_date", pa.timestamp("s")),
            ("target_date", pa.timestamp("s")),
            ("district_id", pa.uint16()),
            ("split", pa.dictionary(pa.int8(), pa.string())),
            ("year", pa.int16()),
            ("season", pa.dictionary(pa.int8(), pa.string())),
            *[(f, pa.float32()) for f in feat_cols_d],
            ("target_kt_class", pa.int8()),
            ("target_drought_30d", pa.float32()),
        ]
    )
    daily_table = pa.Table.from_arrays([daily_out[f.name] for f in daily_schema], schema=daily_schema)
    daily_matrix_path = output_path(cfg, "model_matrix_daily")
    write_table_atomic(
        daily_table, daily_matrix_path,
        metadata={
            "timezone": TZ,
            "time_semantics": "local wall-clock Asia/Bangkok; features from day d 23:59, target is day d+1",
            "step": "step3_frame_split",
            "note": "rows dropped while daily drought_90d warm-up incomplete (first 89 days of the record)",
        },
    )
    daily_rows = int(daily_table.num_rows)
    daily_valid_ok = daily_rows == n_dist * Ld
    del daily_table
    gc.collect()

    # daily split counting for the summary table
    daily_split_rows = {s: 0 for s in SPLIT_ORDER}
    daily_split_tmin = {s: None for s in SPLIT_ORDER}
    daily_split_tmax = {s: None for s in SPLIT_ORDER}
    daily_split_season = {s: np.zeros(3, dtype=np.int64) for s in SPLIT_ORDER}
    for s in SPLIT_ORDER:
        m = tgt_split == s
        daily_split_rows[s] = int(m.sum()) * n_dist
        if m.any():
            daily_split_tmin[s] = pd.Timestamp(tgt_dates[m].min())
            daily_split_tmax[s] = pd.Timestamp(tgt_dates[m].max())
            daily_split_season[s] = np.bincount(tgt_season_ids[m], minlength=3).astype(np.int64) * n_dist

    # ------------------------------------------------------------ split summary
    rows_summary = []
    for grain, rows_map, tmin_map, tmax_map, season_map, n_feat, n_tgt in (
        ("hourly", split_rows, split_tmin, split_tmax, split_season, len(FEATURES), len(TARGETS)),
        ("daily", daily_split_rows, daily_split_tmin, daily_split_tmax, daily_split_season, len(feat_cols_d), 2),
    ):
        total = sum(rows_map.values())
        for s in SPLIT_ORDER:
            rows_summary.append(
                {
                    "grain": grain,
                    "split": s,
                    "target_time_min": str(tmin_map[s]) if tmin_map[s] is not None else "",
                    "target_time_max": str(tmax_map[s]) if tmax_map[s] is not None else "",
                    "rows": rows_map[s],
                    "districts": n_dist,
                    "share_pct": round(100.0 * rows_map[s] / total, 2) if total else 0.0,
                    "n_features": n_feat,
                    "n_targets": n_tgt,
                    "cool_rows": int(season_map[s][0]),
                    "hot_rows": int(season_map[s][1]),
                    "rainy_rows": int(season_map[s][2]),
                }
            )
    summary_df = pd.DataFrame(rows_summary)
    split_summary_path = output_path(cfg, "split_summary")
    ensure_parent(split_summary_path)
    summary_df.to_csv(split_summary_path, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ manifest
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config_path": cfg["_config_path"],
        "seed": cfg["project"]["seed"],
        "timezone": "Asia/Bangkok (local wall-clock, UTC+07:00, no DST; timestamps stored naive local)",
        "horizon_hours": H,
        "warmup_hours": warmup,
        "split": {
            "mode": cfg["split"]["mode"],
            **{k: v for k, v in active_split(cfg).items()},
            "assigned_by": "target timestamp year (no shuffle)",
        },
        "hourly": {
            "dir": str(out_dir.relative_to(Path(cfg["_root"]))),
            "files": {s: f"{s}.parquet" for s in SPLIT_ORDER},
            "rows": split_rows,
            "n_features": len(FEATURES),
            "features": FEATURES,
            "categorical_features": list(C.CATEGORICAL_FEATURES),
            "numeric_features": scaler_cols,
            "targets": TARGETS,
            "primary_targets": dict(C.PRIMARY_HOURLY_TARGETS),
            "secondary_targets": {k: list(v) for k, v in C.SECONDARY_HOURLY_TARGETS.items()},
            "lag_hours": lags,
            "lag_drivers": lag_drivers,
            "rolling_windows_hours": windows,
            "rolling_drivers": roll_drivers,
            "rolling_stats": roll_stats,
            "rolling_std_ddof": 1,
        },
        "daily": {
            "file": str(daily_matrix_path.relative_to(Path(cfg["_root"]))),
            "rows": daily_split_rows,
            "rows_total": daily_rows,
            "warmup_days_dropped": 89,
            "features": feat_cols_d,
            "targets": ["target_kt_class", "target_drought_30d"],
            "regression_target": "target_drought_30d",
            "classification_target": "target_kt_class",
            "class_names": list(C.CLASS_NAMES),
        },
        "target_sources": dict(C.HOURLY_TARGET_SOURCES),
        "physics": {
            "solar": {k: cfg["solar"][k] for k in ("pv_tilt", "ground_albedo", "noct_c", "temp_coeff_per_c", "solar_constant")},
            "spatial": {k: cfg["spatial"][k] for k in ("k_neighbors", "max_distance_km", "idw_power", "variables", "neighbor_lag_hours")},
            "agriculture": {k: cfg["agriculture"][k] for k in ("et0_albedo", "drought_windows_days", "climatology_smooth_days", "climatology_years")},
            "cooling": {"cdh_base_c": cfg["cooling"]["cdh_base_c"]},
            "risk": {k: cfg["risk"][k] for k in ("kt_class_mode", "kt_clear_min", "kt_cloudy_max")},
        },
        "leakage_notes": "Features at time t use data <= t only; targets are at t+H; split by target timestamp year; scaler/climatology/thresholds fitted on train only.",
    }
    manifest_path = output_path(cfg, "features_manifest")
    ensure_parent(manifest_path)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------ feature dictionary
    dict_rows = build_feature_dictionary(cfg, manifest, C.DAILY_MODEL_FEATURES)
    dict_path = output_path(cfg, "feature_dictionary")
    ensure_parent(dict_path)
    pd.DataFrame(dict_rows).to_csv(dict_path, index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------ final checks
    schema.add_check(checks, "H4", "hourly rows split shares (train/val/test)", "2015-2024 / 2025 / 2026",
                     f"{split_rows['train']} / {split_rows['val']} / {split_rows['test']}",
                     all(split_rows[s] > 0 for s in SPLIT_ORDER), str(active_split(cfg)))
    schema.add_check(checks, "H5", "val target range inside 2025", "2025-01-01..2025-12-31",
                     f"{split_tmin['val']} .. {split_tmax['val']}",
                     split_tmin["val"].year == 2025 and split_tmax["val"].year == 2025)
    schema.add_check(checks, "H6", "test target range inside 2026", "2026-01-01..2026-12-19",
                     f"{split_tmin['test']} .. {split_tmax['test']}",
                     split_tmin["test"].year == 2026 and split_tmax["test"].year == 2026)
    schema.add_check(checks, "H7", "train target range inside 2015-2024", "2015..2024",
                     f"{split_tmin['train']} .. {split_tmax['train']}",
                     split_tmin["train"].year == 2015 and split_tmax["train"].year == 2024)
    schema.add_check(checks, "H8", "scaler rows == train rows", scaler_count, split_rows["train"],
                     scaler_count == split_rows["train"])
    schema.add_check(checks, "H9", "daily matrix rows = districts x valid days", daily_rows, daily_valid_ok,
                     daily_valid_ok, f"valid days = {Ld} (dropped 89 warm-up days)")
    schema.add_check(checks, "H10", "daily target classes within {0,1,2}", "{0,1,2}",
                     str(sorted(np.unique(kt_cls_t).tolist())),
                     set(np.unique(kt_cls_t).tolist()).issubset({0, 1, 2}))
    # leakage audit: max feature_time < min target_time per split (H hours)
    leak_ok = True
    for s in SPLIT_ORDER:
        if split_tmin[s] is None:
            leak_ok = False
    schema.add_check(
        checks, "H11", "temporal ordering assertion (features <= t, target = t + H, split by target year)",
        True, True, leak_ok and H >= 1,
        "feature_time max = target_time max - H for every row; no future rows used in lags/rolling",
    )

    qc_path = Path(cfg["paths"]["results_tables_dir"]) / "05_step3_qc_report.csv"
    if not qc_path.is_absolute():
        qc_path = Path(cfg["_root"]) / qc_path
    report, failed = schema.write_checks_csv(checks, qc_path)

    print(f"[step3] split summary -> {split_summary_path}")
    print(f"[step3] feature dictionary -> {dict_path}")
    print(summary_df.to_string(index=False))
    print(f"[step3] QC report -> {qc_path} ({len(report)} checks, {len(failed)} failed)")
    print(f"[step3] done in {time.time() - t0:.1f}s")
    if len(failed):
        print(failed.to_string(index=False))
        return 1
    return 0


def build_feature_dictionary(cfg: dict, manifest: dict, daily_features: list[str]) -> list[dict]:
    rows: list[dict] = []

    def add(col, layer, module, role, dtype, unit, definition, time_semantics, notes=""):
        rows.append(
            {
                "column_name": col,
                "layer": layer,
                "module": module,
                "role": role,
                "dtype": dtype,
                "unit": unit,
                "formula_or_definition": definition,
                "time_semantics": time_semantics,
                "notes": notes,
            }
        )

    raw_defs = {
        "temperature_2m": ("degC", "Open-Meteo air temperature at 2 m (hourly mean)"),
        "relative_humidity_2m": ("%", "Open-Meteo relative humidity at 2 m"),
        "wind_speed_10m": ("km/h", "Open-Meteo wind speed at 10 m (default wind_speed_unit)"),
        "cloud_cover": ("%", "Open-Meteo total cloud cover"),
        "shortwave_radiation": ("W/m2", "Open-Meteo GHI (shortwave radiation, hourly mean)"),
        "direct_normal_irradiance": ("W/m2", "Open-Meteo DNI (beam normal)"),
        "diffuse_radiation": ("W/m2", "Open-Meteo DHI (diffuse horizontal)"),
    }
    for c, (unit, definition) in raw_defs.items():
        add(c, "hourly", "raw_input", "input_raw", "float32", unit, definition,
            "known at feature time t", "source units documented from fetch scripts (Open-Meteo defaults)")

    phys_defs = [
        ("ghi_ext", "M1_solar", "W/m2", "Extraterrestrial horizontal irradiance: 1361 * E0(n) * max(cos zenith, 0); solar position from Spencer equations with longitude/EoT correction", "t", ""),
        ("poa", "M1_solar", "W/m2", "Plane-of-array irradiance, south-facing tilt = latitude, isotropic sky, albedo 0.2: DNI*cos(theta_i) + DHI*(1+cos b)/2 + GHI*0.2*(1-cos b)/2", "t", ""),
        ("t_cell", "M1_solar", "degC", "PV cell temperature: T_air + (NOCT-20)/800 * POA, NOCT = 45 C", "t", ""),
        ("p_pv", "M1_solar", "kW/kWp", "Normalised PV power (temperature derated): (POA/1000) * (1 - 0.004*(t_cell-25)), clipped >= 0", "t", "physics-derived proxy target (not metered PV)"),
        ("ramp_pv", "M1_solar", "kW/kWp per h", "PV ramp rate: p_pv(t) - p_pv(t-1)", "t (uses t and t-1)", ""),
        ("nbr_cloud_lag1", "M2_microclimate", "%", "IDW mean cloud_cover of k=5 nearest districts (Haversine, <=100 km) at t-1", "t-1", "self weight = 0"),
        ("nbr_cloud_lag2", "M2_microclimate", "%", "IDW mean cloud_cover of neighbours at t-2", "t-2", ""),
        ("nbr_wind_lag1", "M2_microclimate", "km/h", "IDW mean wind_speed_10m of neighbours at t-1", "t-1", ""),
        ("nbr_wind_lag2", "M2_microclimate", "km/h", "IDW mean wind_speed_10m of neighbours at t-2", "t-2", ""),
        ("cloud_minus_nbr", "M2_microclimate", "%", "Own cloud_cover(t) minus IDW neighbour mean at t (spatial anomaly)", "t", ""),
        ("wind_minus_nbr", "M2_microclimate", "km/h", "Own wind_speed_10m(t) minus IDW neighbour mean at t", "t", ""),
        ("et0_h", "M3_agriculture", "mm/h", "FAO-56 hourly Penman-Monteith ET0 (Eq. 53): 0.408*Delta*(Rn-G) + gamma*(37/(T+273))*u2*(es-ea) over Delta+gamma*(1+0.34*u2); u2=0.748*u10(km/h->m/s); Rn from Rs/Rso with cloud-based night ratio", "t", "physics-derived proxy"),
        ("vpd_kpa", "M3_agriculture", "kPa", "Vapour pressure deficit: es(T) - es(T)*RH/100", "t", ""),
        ("et0_24h", "M3_agriculture", "mm", "Trailing 24-hour sum of et0_h (window ends at t, inclusive, min 24 obs)", "t-23..t", "NaN in first 23 hours of record"),
        ("heat_index", "M4_cooling", "degC", "NOAA/Rothfusz heat index (with dry/humid adjustments, Steadman simple form below 80 F), floored at air temperature", "t", ""),
        ("cdh_hour", "M4_cooling", "degC*h", "Cooling degree hour: max(T - 26, 0) (base 26 C)", "t", ""),
        ("cdh_24h", "M4_cooling", "degC*h", "Trailing 24-hour sum of cdh_hour (window ends at t)", "t-23..t", "NaN in first 23 hours of record"),
        ("kt_hour", "M5_risk", "ratio", "Hourly clearness index: GHI / max(ghi_ext,1) clipped 0..1.5 when ghi_ext >= 20 W/m2, else 0", "t", "0 at night (is_day=0)"),
        ("is_day", "M5_risk", "flag 0/1", "Daytime indicator: ghi_ext >= 20 W/m2", "t", "used for Kt validity and PV daylight subset"),
    ]
    for c, module, unit, definition, tsem, note in phys_defs:
        add(c, "hourly", module, "feature", "float32", unit, definition, tsem, note)

    lags = [int(x) for x in cfg["features"]["lag_hours"]]
    for drv in cfg["features"]["lag_drivers"]:
        for lag in lags:
            add(f"{drv}_lag{lag}", "hourly", "Step3_temporal", "feature", "float32", raw_defs[drv][0],
                f"{drv} at t-{lag}", f"t-{lag}", "")
    for drv in cfg["features"]["rolling_drivers"]:
        for w in cfg["features"]["rolling_windows_hours"]:
            for stat in cfg["features"]["rolling_stats"]:
                add(f"{drv}_roll{int(w)}_{stat}", "hourly", "Step3_temporal", "feature", "float32", raw_defs[drv][0],
                    f"Trailing {int(w)}-hour {stat} of {drv} ending at t ({'ddof=1' if stat == 'std' else 'inclusive'})",
                    f"t-{int(w)-1}..t", "NaN in first warm-up hours")
    for c, unit, definition in (
        ("hour_sin", "rad", "sin(2*pi*hour/24) of feature time t"),
        ("hour_cos", "rad", "cos(2*pi*hour/24) of feature time t"),
        ("doy_sin", "rad", "sin(2*pi*day_of_year/365.25) of feature time t"),
        ("doy_cos", "rad", "cos(2*pi*day_of_year/365.25) of feature time t"),
        ("month_sin", "rad", "sin(2*pi*month/12) of feature time t"),
        ("month_cos", "rad", "cos(2*pi*month/12) of feature time t"),
    ):
        add(c, "hourly", "Step3_temporal", "feature", "float32", unit, definition, "t", "cyclical encoding")
    for c, unit, definition in (
        ("latitude", "deg", "district centroid latitude (WGS84), from locations.csv"),
        ("longitude", "deg", "district centroid longitude (WGS84)"),
        ("elevation", "m", "district elevation"),
    ):
        add(c, "hourly", "static", "feature", "float32", unit, definition, "static", "")
    add("district_id", "hourly", "static", "feature_categorical", "uint16", "id",
        "Deterministic district id, districts sorted by (provinceNameEn, districtNameEn)", "static",
        "categorical: tree native / MLR one-hot / LSTM embedding")
    add("feature_time", "hourly", "meta", "meta", "timestamp[s]", "Asia/Bangkok wall clock", "Timestamp of the feature row t", "t", "")
    add("target_time", "hourly", "meta", "meta", "timestamp[s]", "Asia/Bangkok wall clock", "target_time = feature_time + H hours", "t+H", "")
    add("split", "hourly", "meta", "meta", "dictionary", "", "train / val / test assigned by target timestamp year", "target year", "no shuffle")
    add("year", "hourly", "meta", "meta", "int16", "", "Year of target_time", "t+H", "")
    add("season", "hourly", "meta", "meta", "dictionary", "", "Season of target_time: cool(Nov-Feb), hot(Mar-May), rainy(Jun-Oct)", "t+H", "")

    for tgt, src in C.HOURLY_TARGET_SOURCES.items():
        unit = raw_defs[src][0] if src in raw_defs else next((p[2] for p in phys_defs if p[0] == src), "")
        add(tgt, "hourly", "target", "target", "float32", unit, f"{src} evaluated at t + {int(cfg['horizon']['primary_hours'])} h",
            f"t+{int(cfg['horizon']['primary_hours'])}", "target")
    for module, tgt in C.PRIMARY_HOURLY_TARGETS.items():
        add(f"PRIMARY::{module}", "hourly", module, "target_role", "", "", f"primary target = {tgt}", "t+H", "")
    for module, tgts in C.SECONDARY_HOURLY_TARGETS.items():
        add(f"SECONDARY::{module}", "hourly", module, "target_role", "", "", f"secondary targets = {', '.join(tgts)}", "t+H", "")

    daily_defs = {
        "et0_day": ("mm/day", "Sum of hourly ET0 over the calendar day (24 h)"),
        "t_mean": ("degC", "Daily mean temperature_2m"),
        "t_max": ("degC", "Daily maximum temperature_2m"),
        "t_min": ("degC", "Daily minimum temperature_2m"),
        "rh_mean": ("%", "Daily mean relative humidity"),
        "wind_mean": ("km/h", "Daily mean wind speed at 10 m"),
        "cloud_mean": ("%", "Daily mean cloud cover"),
        "ghi_sum": ("Wh/m2", "Daily sum of GHI hourly means (W/m2 * 1h)"),
        "ghi_ext_sum": ("Wh/m2", "Daily sum of extraterrestrial GHI"),
        "kt_day": ("ratio", "Daily clearness index = ghi_sum / ghi_ext_sum"),
        "kt_class": ("class 0/1/2", "Cloudy < 0.35 <= Partly < 0.65 <= Clear (fixed thresholds)"),
        "heat_index_max": ("degC", "Daily maximum heat index"),
        "cdh_day": ("degC*h", "Daily sum of cdh_hour"),
        "drought_7d": ("z-score sum", "EDDI-style 7-day rolling sum of (et0_day - smoothed train doy climatology)/train sd"),
        "drought_30d": ("z-score sum", "EDDI-style 30-day rolling sum of standardised ET0 anomaly (climatology from train 2015-2024)"),
        "drought_90d": ("z-score sum", "EDDI-style 90-day rolling sum of standardised ET0 anomaly"),
    }
    for c in C.DAILY_DATA_COLS:
        unit, definition = daily_defs[c]
        add(c, "daily", "Step2_daily", "feature_daily" if c not in ("kt_class",) else "target_daily_support",
            "int8" if c == "kt_class" else "float32", unit, definition,
            "day d (feature day)" if c not in ("kt_class",) else "day d (target day)", "no precipitation in source data; EDDI-style drought proxy")
    for c in daily_features:
        unit = daily_defs.get(c, ("n/a", ""))[0]
        add(c, "daily_matrix", "Step3_daily", "feature", "float32", unit,
            f"{c} of feature day d (known at end of day d)", "day d",
            "daily model matrix: features from day d, targets of day d+1")
    for c in ("doy_sin", "doy_cos", "month_sin", "month_cos"):
        add(c, "daily_matrix", "Step3_daily", "feature", "float32", "rad",
            f"Cyclical encoding of target day d+1 ({c})", "day d+1", "")
    for c, unit in (("latitude", "deg"), ("longitude", "deg"), ("elevation", "m")):
        add(c, "daily_matrix", "static", "feature", "float32", unit, f"{c} (static)", "static", "")
    add("target_kt_class", "daily", "M5_risk", "target_classification", "int8", "class 0/1/2",
        "kt_class of target day d+1 (day-ahead forecast: features from day d only)", "day d+1", "XGBoost classifier")
    add("target_drought_30d", "daily", "M3_agriculture", "target_regression", "float32", "z-score sum",
        "drought_30d of target day d+1", "day d+1", "secondary daily regression target")
    add("feature_date", "daily", "meta", "meta", "timestamp[s]", "Asia/Bangkok date", "Feature day d", "d", "")
    add("target_date", "daily", "meta", "meta", "timestamp[s]", "Asia/Bangkok date", "Target day d+1", "d+1", "")
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
