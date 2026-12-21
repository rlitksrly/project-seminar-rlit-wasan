"""Step 2 - Feature & Target Engineering (5 modules), hourly + daily features.

Reads : artifacts/interim/merged_hourly.parquet, artifacts/interim/location_master.parquet
Writes: artifacts/interim/features_hourly.parquet  (sorted district_id, time)
        artifacts/interim/features_daily.parquet   (sorted district_id, date)
        results/tables/02_feature_qc_report.csv

Modules
  M1 Solar        : solar geometry -> POA -> cell temperature -> P_PV, ramp rate
  M2 Microclimate : Haversine kNN/IDW neighbour lags (cloud, wind) at t-1, t-2
  M3 Agriculture  : FAO-56 hourly ET0, VPD, 24h ET0, EDDI-style drought index (daily)
  M4 Cooling      : Heat Index (Rothfusz), CDH (base 26 C), 24h CDH
  M5 Risk         : hourly clearness index Kt; daily Kt + 3-class weather regime

Run: venv/Scripts/python.exe -u -m src.step2_features
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import columns as C
from src.common import cooling, et0, schema, solar, spatial
from src.common.config import (
    SEASON_ORDER,
    ensure_parent,
    load_config,
    output_path,
    set_seed,
)
from src.common.io_parquet import TZ, write_table_atomic

HOURLY_SCHEMA = pa.schema(
    [("time", pa.timestamp("s")), ("district_id", pa.uint16())]
    + [(c, pa.float32()) for c in C.HOURLY_DATA_COLS]
)

DAILY_SCHEMA = pa.schema(
    [("date", pa.timestamp("s")), ("district_id", pa.uint16())]
    + [(c, pa.int8() if c == "kt_class" else pa.float32()) for c in C.DAILY_DATA_COLS]
)


def shift_rows(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    if k < arr.shape[0]:
        out[k:] = arr[:-k]
    return out


def rolling_sum(arr: np.ndarray, window: int) -> np.ndarray:
    df = pd.DataFrame(arr)
    return df.rolling(window, min_periods=window).sum().to_numpy(dtype=np.float32)


def flat_district_major(arr: np.ndarray) -> np.ndarray:
    """(T, n) -> district-major flat vector (district 0 all times, district 1 ...)."""
    return np.ascontiguousarray(arr.T).reshape(-1)


def _stats_init(names):
    return {n: [np.inf, -np.inf, 0.0, 0, 0] for n in names}


def _stats_update(acc, name, arr):
    a = np.asarray(arr, dtype=np.float32)
    nan = int(np.isnan(a).sum())
    finite = np.isfinite(a)
    if finite.any():
        vals = a[finite]
        s = acc[name]
        s[0] = min(s[0], float(vals.min()))
        s[1] = max(s[1], float(vals.max()))
        s[2] += float(vals.sum(dtype=np.float64))
        s[3] += int(vals.size)
        s[4] += nan


def _daily_reduce(a: np.ndarray, d: int, n: int, how: str) -> np.ndarray:
    x = np.ascontiguousarray(a).reshape(d, 24, n)
    if how == "sum":
        return x.sum(axis=1, dtype=np.float32)
    if how == "mean":
        return x.mean(axis=1, dtype=np.float32)
    if how == "max":
        return x.max(axis=1)
    if how == "min":
        return x.min(axis=1)
    raise ValueError(how)


def main() -> int:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    t0 = time.time()
    checks: list[dict] = []

    master = pq.read_table(output_path(cfg, "location_master")).to_pandas()
    n_dist = len(master)
    lat = master["latitude"].to_numpy(dtype=np.float64)
    lon = master["longitude"].to_numpy(dtype=np.float64)
    elev = master["elevation"].to_numpy(dtype=np.float32)

    t_exp = int(cfg["input"]["expected_hours_total"])
    n_days = t_exp // 24
    merged_path = output_path(cfg, "merged_hourly")

    # ------------------------------------------------------------ time vector
    ts_tbl = pq.read_table(
        merged_path, columns=["time"], filters=[("district_id", "==", 0)]
    )
    ts = ts_tbl["time"].to_pandas()
    if len(ts) != t_exp:
        raise ValueError(f"Expected {t_exp} hourly rows for district 0, got {len(ts)}")
    ts_np = ts.dt.tz_localize(None).to_numpy() if getattr(ts.dt, "tz", None) else ts.to_numpy()
    t_idx = pd.DatetimeIndex(ts_np)
    doy = t_idx.day_of_year.to_numpy(dtype=np.float32)
    hour = t_idx.hour.to_numpy(dtype=np.float32)
    minute = t_idx.minute.to_numpy(dtype=np.float32)
    daily_dates = pd.DatetimeIndex(ts_np[::24]).to_numpy()
    schema.add_check(checks, "F1", "daily reshape grid (hours = days x 24)", t_exp, n_days * 24,
                     n_days * 24 == t_exp)

    # ------------------------------------------------------------ spatial weights
    wcfg = cfg["spatial"]
    W, n_within = spatial.build_neighbor_weights(
        lat, lon, k=int(wcfg["k_neighbors"]), max_dist_km=float(wcfg["max_distance_km"]),
        power=float(wcfg["idw_power"]),
    )
    row_sums = W.sum(axis=1)
    diag_max = float(np.abs(np.diag(W)).max())
    schema.add_check(
        checks, "S1", "spatial weights: no self influence (diag == 0)", 0.0, f"{diag_max:.6f}", diag_max == 0.0,
    )
    schema.add_check(
        checks, "S2", "spatial weights: rows sum to 1", 1.0, f"{row_sums.min():.6f}..{row_sums.max():.6f}",
        bool(np.allclose(row_sums, 1.0, atol=1e-6)),
    )
    schema.add_check(
        checks, "S3", f"neighbours within {wcfg['max_distance_km']} km (k={wcfg['k_neighbors']})",
        f">= k all districts", f"min={int(n_within.min())} max={int(n_within.max())}",
        bool((n_within > 0).all()), "districts with fewer than k inside radius fall back to k nearest",
    )
    W32 = W.astype(np.float32)

    # ------------------------------------------------------------ full cloud/wind for neighbour lags
    cw = pq.read_table(merged_path, columns=["cloud_cover", "wind_speed_10m"])
    cloud_all = np.ascontiguousarray(
        cw["cloud_cover"].to_numpy(zero_copy_only=False).astype(np.float32).reshape(n_dist, t_exp).T
    )
    wind_all = np.ascontiguousarray(
        cw["wind_speed_10m"].to_numpy(zero_copy_only=False).astype(np.float32).reshape(n_dist, t_exp).T
    )
    del cw
    gc.collect()

    # ------------------------------------------------------------ outputs
    hourly_path = output_path(cfg, "features_hourly")
    ensure_parent(hourly_path)
    hourly_tmp = hourly_path.parent / (hourly_path.name + ".tmp")
    if hourly_tmp.exists():
        hourly_tmp.unlink()
    writer = pq.ParquetWriter(hourly_tmp, HOURLY_SCHEMA, compression="zstd")

    chunk = int(cfg["features"]["district_chunk_size"])
    warmup = int(cfg["features"]["warmup_hours"])
    cdh_base = float(cfg["cooling"]["cdh_base_c"])
    weather_cols = C.WEATHER_COLS

    stat_names = [
        "p_pv", "poa", "t_cell", "ramp_pv", "et0_h", "vpd_kpa", "et0_24h",
        "heat_index", "cdh_hour", "cdh_24h", "kt_hour", "is_day", "ghi_ext",
        "nbr_cloud_lag1", "nbr_cloud_lag2", "nbr_wind_lag1", "nbr_wind_lag2",
        "cloud_minus_nbr", "wind_minus_nbr",
    ]
    acc = _stats_init(stat_names)
    daily_acc = _stats_init(["et0_day", "kt_day", "cdh_day", "heat_index_max"])

    # special QC accumulators
    qc = {
        "nan_after_warmup": 0,
        "pv_night_max": -np.inf,
        "pv_min": np.inf,
        "pv_max": -np.inf,
        "poa_min": np.inf,
        "et0_min": np.inf,
        "et0_max": -np.inf,
        "hi_minus_t_min": np.inf,
        "tcell_minus_t_min": np.inf,
        "cdh_min": np.inf,
        "cdh_max": -np.inf,
        "kt_min": np.inf,
        "kt_max": -np.inf,
        "kt_day_min": np.inf,
        "kt_day_max": -np.inf,
        "kt_hday_min": np.inf,
        "kt_hday_max": -np.inf,
        "vpd_min": np.inf,
        "ramp_abs_max": 0.0,
        "hourly_nan_total": 0,
    }

    daily_parts: list[dict[str, np.ndarray]] = []

    for d0 in range(0, n_dist, chunk):
        d1 = min(d0 + chunk, n_dist)
        n = d1 - d0
        tbl = pq.read_table(
            merged_path,
            columns=weather_cols,
            filters=[("district_id", ">=", d0), ("district_id", "<", d1)],
        )
        raw = {}
        for c in weather_cols:
            raw[c] = np.ascontiguousarray(
                tbl[c].to_numpy(zero_copy_only=False).astype(np.float32).reshape(n, t_exp).T
            )
        del tbl
        temp = raw["temperature_2m"]
        rh = raw["relative_humidity_2m"]
        wind = raw["wind_speed_10m"]
        cloud = raw["cloud_cover"]
        ghi = raw["shortwave_radiation"]
        dni = raw["direct_normal_irradiance"]
        dhi = raw["diffuse_radiation"]

        # ---------------- M1 solar
        cos_zen, g_ext, cos_inc = solar.solar_geometry(doy, hour, minute, lat[d0:d1], lon[d0:d1], cfg)
        poa, t_cell, p_pv = solar.pv_features(ghi, dni, dhi, temp, cos_inc, lat[d0:d1], cfg)
        ramp_pv = p_pv - shift_rows(p_pv, 1)

        # ---------------- M5 hourly clearness
        kt_hour, is_day = solar.clearness_hourly(ghi, g_ext)

        # ---------------- M3 / M4
        et0_h, vpd = et0.et0_hourly(temp, rh, wind, ghi, g_ext, cos_zen, cloud, elev[d0:d1], cfg)
        et0_24h = rolling_sum(et0_h, 24)
        heat_index = cooling.heat_index_c(temp, rh)
        cdh_hour = cooling.cdh_hour(temp, cdh_base)
        cdh_24h = rolling_sum(cdh_hour, 24)

        # ---------------- M2 spatial neighbour lags
        Wc = W32[d0:d1]
        nbr_cloud_t = cloud_all @ Wc.T
        nbr_wind_t = wind_all @ Wc.T
        nbr_cloud_lag1 = shift_rows(nbr_cloud_t, 1)
        nbr_cloud_lag2 = shift_rows(nbr_cloud_t, 2)
        nbr_wind_lag1 = shift_rows(nbr_wind_t, 1)
        nbr_wind_lag2 = shift_rows(nbr_wind_t, 2)
        cloud_minus_nbr = cloud - nbr_cloud_t
        wind_minus_nbr = wind - nbr_wind_t

        arrays = {
            **raw,
            "ghi_ext": g_ext,
            "poa": poa,
            "t_cell": t_cell,
            "p_pv": p_pv,
            "ramp_pv": ramp_pv,
            "nbr_cloud_lag1": nbr_cloud_lag1,
            "nbr_cloud_lag2": nbr_cloud_lag2,
            "nbr_wind_lag1": nbr_wind_lag1,
            "nbr_wind_lag2": nbr_wind_lag2,
            "cloud_minus_nbr": cloud_minus_nbr,
            "wind_minus_nbr": wind_minus_nbr,
            "et0_h": et0_h,
            "vpd_kpa": vpd,
            "et0_24h": et0_24h,
            "heat_index": heat_index,
            "cdh_hour": cdh_hour,
            "cdh_24h": cdh_24h,
            "kt_hour": kt_hour,
            "is_day": is_day,
        }

        # ---------------- QC accumulators
        for name in stat_names:
            _stats_update(acc, name, arrays[name])
        for name, arr in arrays.items():
            qc["hourly_nan_total"] += int(np.isnan(arr).sum())
            sub = arr[warmup:]
            if sub.size:
                qc["nan_after_warmup"] += int(np.isnan(sub).sum())
        no_sun = (ghi <= 0.0) & (dni <= 0.0) & (dhi <= 0.0)
        if no_sun.any():
            qc["pv_night_max"] = max(qc["pv_night_max"], float(np.nanmax(p_pv[no_sun])))
        qc["pv_min"] = min(qc["pv_min"], float(p_pv.min()))
        qc["pv_max"] = max(qc["pv_max"], float(p_pv.max()))
        qc["poa_min"] = min(qc["poa_min"], float(poa.min()))
        qc["et0_min"] = min(qc["et0_min"], float(et0_h.min()))
        qc["et0_max"] = max(qc["et0_max"], float(et0_h.max()))
        qc["hi_minus_t_min"] = min(qc["hi_minus_t_min"], float((heat_index - temp).min()))
        qc["tcell_minus_t_min"] = min(qc["tcell_minus_t_min"], float((t_cell - temp).min()))
        qc["cdh_min"] = min(qc["cdh_min"], float(cdh_hour.min()))
        qc["cdh_max"] = max(qc["cdh_max"], float(cdh_hour.max()))
        qc["kt_min"] = min(qc["kt_min"], float(kt_hour.min()))
        qc["kt_max"] = max(qc["kt_max"], float(kt_hour.max()))
        day = is_day == 1
        if day.any():
            qc["kt_hday_min"] = min(qc["kt_hday_min"], float(kt_hour[day].min()))
            qc["kt_hday_max"] = max(qc["kt_hday_max"], float(kt_hour[day].max()))
        qc["vpd_min"] = min(qc["vpd_min"], float(vpd.min()))
        qc["ramp_abs_max"] = max(qc["ramp_abs_max"], float(np.nanmax(np.abs(ramp_pv))))

        # ---------------- write hourly chunk (district-major)
        out_arrays = {
            "time": pa.array(np.tile(ts_np, n), type=pa.timestamp("s")),
            "district_id": pa.array(np.repeat(np.arange(d0, d1, dtype=np.uint16), t_exp), type=pa.uint16()),
        }
        for c in C.HOURLY_DATA_COLS:
            out_arrays[c] = pa.array(flat_district_major(arrays[c]), type=pa.float32())
        chunk_table = pa.Table.from_arrays([out_arrays[f.name] for f in HOURLY_SCHEMA], schema=HOURLY_SCHEMA)
        writer.write_table(chunk_table)
        del chunk_table, out_arrays, arrays
        gc.collect()

        # ---------------- daily aggregates (complete 24h days)
        daily_arrays = {
            "et0_day": _daily_reduce(et0_h, n_days, n, "sum"),
            "t_mean": _daily_reduce(temp, n_days, n, "mean"),
            "t_max": _daily_reduce(temp, n_days, n, "max"),
            "t_min": _daily_reduce(temp, n_days, n, "min"),
            "rh_mean": _daily_reduce(rh, n_days, n, "mean"),
            "wind_mean": _daily_reduce(wind, n_days, n, "mean"),
            "cloud_mean": _daily_reduce(cloud, n_days, n, "mean"),
            "ghi_sum": _daily_reduce(ghi, n_days, n, "sum"),
            "ghi_ext_sum": _daily_reduce(g_ext, n_days, n, "sum"),
            "heat_index_max": _daily_reduce(heat_index, n_days, n, "max"),
            "cdh_day": _daily_reduce(cdh_hour, n_days, n, "sum"),
        }
        daily_arrays["kt_day"] = np.clip(
            daily_arrays["ghi_sum"] / np.maximum(daily_arrays["ghi_ext_sum"], 1e-3), 0.0, 1.5
        ).astype(np.float32)
        daily_arrays["kt_class"] = np.where(
            daily_arrays["kt_day"] < cfg["risk"]["kt_cloudy_max"], 0,
            np.where(daily_arrays["kt_day"] < cfg["risk"]["kt_clear_min"], 1, 2),
        ).astype(np.int8)
        for name in ("et0_day", "kt_day", "cdh_day", "heat_index_max"):
            _stats_update(daily_acc, name, daily_arrays[name])
        qc["kt_day_min"] = min(qc["kt_day_min"], float(daily_arrays["kt_day"].min()))
        qc["kt_day_max"] = max(qc["kt_day_max"], float(daily_arrays["kt_day"].max()))
        part = {
            "district_id": np.repeat(np.arange(d0, d1, dtype=np.uint16), n_days),
            "date": np.tile(daily_dates, n),
        }
        for k, v in daily_arrays.items():
            part[k] = flat_district_major(v)
        daily_parts.append(part)
        print(f"[step2] chunk districts {d0:02d}-{d1 - 1:02d} done ({time.time() - t0:.1f}s)")
        del raw, daily_arrays, part, nbr_cloud_t, nbr_wind_t
        gc.collect()

    writer.close()
    os.replace(hourly_tmp, hourly_path)

    # ------------------------------------------------------------ daily table + drought + kt_class
    daily = {k: np.concatenate([p[k] for p in daily_parts]) for k in daily_parts[0].keys()}
    del daily_parts
    gc.collect()
    n_rows_daily = len(daily["district_id"])
    if n_rows_daily != n_dist * n_days:
        raise ValueError(f"daily row count mismatch {n_rows_daily} != {n_dist * n_days}")

    et0_w = daily["et0_day"].reshape(n_dist, n_days).T.astype(np.float64)  # (D, N)
    doy_d = pd.DatetimeIndex(daily_dates).day_of_year.to_numpy()
    year_d = pd.DatetimeIndex(daily_dates).year.to_numpy()
    cl_years = cfg["agriculture"]["climatology_years"]
    train_mask = (year_d >= int(cl_years[0])) & (year_d <= int(cl_years[1]))

    sums = np.zeros((366, n_dist), dtype=np.float64)
    cnt = np.zeros(366, dtype=np.float64)
    np.add.at(sums, doy_d[train_mask] - 1, et0_w[train_mask])
    np.add.at(cnt, doy_d[train_mask] - 1, 1.0)
    clim = sums / np.maximum(cnt, 1.0)[:, None]
    smooth = int(cfg["agriculture"]["climatology_smooth_days"])
    pad = smooth // 2
    ext = np.concatenate([clim[-pad:], clim, clim[:pad]], axis=0)
    clim_sm = np.lib.stride_tricks.sliding_window_view(ext, smooth, axis=0).mean(axis=2)
    sd = et0_w[train_mask].std(axis=0, ddof=1)
    if not (sd > 0).all():
        raise ValueError("Zero ET0 std for some district")
    z = (et0_w - clim_sm[doy_d - 1]) / sd[None, :]
    zdf = pd.DataFrame(z)
    for w in cfg["agriculture"]["drought_windows_days"]:
        dname = f"drought_{int(w)}d"
        daily[dname] = flat_district_major(
            zdf.rolling(int(w), min_periods=int(w)).sum().to_numpy(dtype=np.float32)
        )
        if dname not in C.DAILY_DATA_COLS:
            raise ValueError(f"unexpected drought column {dname}")

    if cfg["risk"]["kt_class_mode"] == "tercile":
        kt_w = daily["kt_day"].reshape(n_dist, n_days).T
        q33, q67 = np.quantile(kt_w[train_mask], [cfg["risk"]["kt_tercile_q"][0], cfg["risk"]["kt_tercile_q"][1]])
        daily["kt_class"] = np.where(daily["kt_day"] < q33, 0, np.where(daily["kt_day"] < q67, 1, 2)).astype(np.int8)

    class_counts = np.bincount(daily["kt_class"].astype(np.int64), minlength=3)
    daily["date"] = daily["date"].astype("datetime64[s]")
    out_daily = {}
    for f in DAILY_SCHEMA:
        col = daily[f.name]
        if f.type == pa.float32():
            out_daily[f.name] = pa.array(col.astype(np.float32), type=pa.float32())
        elif f.type == pa.int8():
            out_daily[f.name] = pa.array(col.astype(np.int8), type=pa.int8())
        else:
            out_daily[f.name] = pa.array(col, type=f.type)
    daily_table = pa.Table.from_arrays([out_daily[f.name] for f in DAILY_SCHEMA], schema=DAILY_SCHEMA)
    daily_path = output_path(cfg, "features_daily")
    write_table_atomic(
        daily_table, daily_path,
        metadata={
            "timezone": TZ,
            "time_semantics": "local wall-clock Asia/Bangkok (UTC+07:00), date at 00:00",
            "step": "step2_features",
            "kt_class_rule": f"Cloudy < {cfg['risk']['kt_cloudy_max']} <= Partly < {cfg['risk']['kt_clear_min']} <= Clear",
            "drought_definition": "EDDI-style: rolling sum of (daily ET0 - smoothed train doy climatology)/train sd",
        },
    )
    del daily, daily_table
    gc.collect()

    # ------------------------------------------------------------ QC checks
    schema.add_check(checks, "F2", "features hourly features with NaN after 24h warm-up", 0,
                     qc["nan_after_warmup"], qc["nan_after_warmup"] == 0,
                     f"total NaN cells in raw feature arrays (incl. warm-up) = {qc['hourly_nan_total']}")
    schema.add_check(checks, "F3", "P_PV == 0 when all radiation inputs are 0 (no sun)", 0.0, f"{qc['pv_night_max']:.3g}",
                     qc["pv_night_max"] == 0.0,
                     "Open-Meteo radiation is an hourly mean, solar geometry is instantaneous; boundary hours may have small positive radiation when ghi_ext=0")
    schema.add_check(checks, "F4", "P_PV physically plausible range (kW/kWp)", "0 .. 1.2",
                     f"{qc['pv_min']:.3f} .. {qc['pv_max']:.3f}",
                     0.0 <= qc["pv_min"] and qc["pv_max"] <= 1.2)
    schema.add_check(checks, "F5", "POA irradiance non-negative", ">= 0", f"min={qc['poa_min']:.3g}",
                     qc["poa_min"] >= 0.0)
    schema.add_check(checks, "F6", "cell temperature >= air temperature", ">= 0", f"min(Tcell-T)={qc['tcell_minus_t_min']:.3g}",
                     qc["tcell_minus_t_min"] >= -1e-4)
    schema.add_check(checks, "F7", "ET0 hourly range (mm/h)", "0 .. 2.0",
                     f"{qc['et0_min']:.3f} .. {qc['et0_max']:.3f}",
                     qc["et0_min"] >= 0.0 and qc["et0_max"] <= 2.0)
    et0_day_mean = daily_acc["et0_day"][2] / max(daily_acc["et0_day"][3], 1)
    schema.add_check(checks, "F8", "ET0 daily mean (mm/day)", "1.5 .. 7.0", f"{et0_day_mean:.2f}",
                     1.5 <= et0_day_mean <= 7.0,
                     f"daily min={daily_acc['et0_day'][0]:.2f} max={daily_acc['et0_day'][1]:.2f}")
    schema.add_check(checks, "F9", "VPD >= 0 kPa", ">= 0", f"min={qc['vpd_min']:.4g}", qc["vpd_min"] >= -1e-5)
    schema.add_check(checks, "F10", "Heat Index >= air temperature", ">= 0", f"min(HI-T)={qc['hi_minus_t_min']:.3g}",
                     qc["hi_minus_t_min"] >= -1e-4)
    schema.add_check(checks, "F11", "CDH hourly range (degC*h)", "0 .. 25",
                     f"{qc['cdh_min']:.2f} .. {qc['cdh_max']:.2f}",
                     qc["cdh_min"] >= 0.0 and qc["cdh_max"] <= 25.0)
    schema.add_check(checks, "F12", "Kt hourly range (0..1.5), daytime range", "0 .. 1.5",
                     f"all={qc['kt_min']:.3f}..{qc['kt_max']:.3f}; day(g_ext>=20)={qc['kt_hday_min']:.3f}..{qc['kt_hday_max']:.3f}",
                     0.0 <= qc["kt_min"] and qc["kt_max"] <= 1.5 and qc["kt_hday_max"] <= 1.5)
    schema.add_check(checks, "F13", "Kt daily range", "0 .. 1.2",
                     f"{qc['kt_day_min']:.3f} .. {qc['kt_day_max']:.3f}",
                     0.0 <= qc["kt_day_min"] and qc["kt_day_max"] <= 1.2)
    schema.add_check(checks, "F14", "PV ramp magnitude max (kW/kWp per hour)", "<= 1.5",
                     f"{qc['ramp_abs_max']:.3f}", qc["ramp_abs_max"] <= 1.5)
    schema.add_check(
        checks, "F15", "daily Kt class distribution (Cloudy/Partly/Clear rows)", "sum = daily rows",
        f"{int(class_counts[0])} / {int(class_counts[1])} / {int(class_counts[2])}",
        int(class_counts.sum()) == n_rows_daily,
        f"rule: Cloudy < {cfg['risk']['kt_cloudy_max']} <= Partly < {cfg['risk']['kt_clear_min']} <= Clear (mode={cfg['risk']['kt_class_mode']})",
    )
    print("[step2] ET0 daily mean=%.2f mm/day, Kt daily range %.3f..%.3f, P_PV max=%.3f, P_PV night max=%.3g"
          % (et0_day_mean, qc["kt_day_min"], qc["kt_day_max"], qc["pv_max"], qc["pv_night_max"]))

    del cloud_all, wind_all
    gc.collect()
    report, failed = schema.write_checks_csv(checks, output_path(cfg, "feature_qc_report"))
    print(f"[step2] features_hourly -> {hourly_path}")
    print(f"[step2] features_daily  -> {daily_path}")
    print(f"[step2] QC report -> {output_path(cfg, 'feature_qc_report')} ({len(report)} checks, {len(failed)} failed)")
    print(f"[step2] done in {time.time() - t0:.1f}s")
    if len(failed):
        print(failed.to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
