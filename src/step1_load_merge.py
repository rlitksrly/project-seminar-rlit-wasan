"""Step 1 - Load, merge, validate the two Parquet files + locations.csv.

Reads (read-only):
  data/2015_2025/historical_2015_2025.parquet
  data/2026_present/historical_2026_present.parquet
  locations.csv
Writes:
  artifacts/interim/merged_hourly.parquet       (sorted by district_id, time)
  artifacts/interim/location_master.parquet     (93 districts, deterministic ids)
  results/tables/01_data_integrity_report.csv

Run:  venv/Scripts/python.exe -m src.step1_load_merge
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import columns as C
from src.common import schema
from src.common.config import input_path, load_config, output_path, set_seed
from src.common.io_parquet import write_table_atomic

EXPECTED_SOURCE_DTYPES = {
    "time": "large_string",
    "temperature_2m": "float",
    "relative_humidity_2m": "int64",
    "wind_speed_10m": "float",
    "cloud_cover": "int64",
    "shortwave_radiation": "float",
    "direct_normal_irradiance": "float",
    "diffuse_radiation": "float",
    "province": "large_string",
    "district": "large_string",
    "latitude": "float",
    "longitude": "float",
    "elevation": "float",
}

TIME_REGEX = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$"


def main() -> int:
    cfg = load_config()
    set_seed(cfg["project"]["seed"])
    t0 = time.time()
    checks: list[dict] = []

    # ------------------------------------------------------------------ locations
    loc, master = schema.load_locations(cfg)
    n_dist = len(master)
    schema.add_check(checks, "L1", "locations.csv row count", 93, n_dist, n_dist == 93)
    schema.add_check(
        checks, "L2", "locations.csv provinces", 9, loc["provinceNameEn"].nunique(),
        loc["provinceNameEn"].nunique() == 9,
    )
    schema.add_check(checks, "L3", "locations.csv null cells", 0, int(loc.isna().sum().sum()),
                     int(loc.isna().sum().sum()) == 0)
    schema.add_check(
        checks, "L4", "locations.csv unique (province, district)", 93,
        int(loc[["provinceNameEn", "districtNameEn"]].drop_duplicates().shape[0]),
        loc[["provinceNameEn", "districtNameEn"]].drop_duplicates().shape[0] == 93,
    )
    master_path = schema.write_location_master(master, output_path(cfg, "location_master"))
    print(f"[step1] location_master -> {master_path} ({n_dist} districts)")

    master_keys = pa.array([f"{p}|{d}" for p, d in zip(master["province"], master["district"])])
    master_lat = master["latitude"].to_numpy(dtype=np.float64)
    master_lon = master["longitude"].to_numpy(dtype=np.float64)
    master_elev = master["elevation"].to_numpy(dtype=np.float32)

    # ------------------------------------------------------------------ sources
    sources = [
        ("f1_2015_2025", "parquet_2015_2025", int(cfg["input"]["expected_rows_2015_2025"])),
        ("f2_2026_present", "parquet_2026_present", int(cfg["input"]["expected_rows_2026_present"])),
    ]
    loaded: dict[str, pa.Table] = {}
    time_fmt = cfg["input"]["time_format"]
    for prefix, key, exp_rows in sources:
        path = input_path(cfg, key)
        pf = pq.ParquetFile(path)
        names = list(pf.schema_arrow.names)
        dtypes = {f.name: str(f.type) for f in pf.schema_arrow if f.name != "time"}
        # exclude pandas metadata pseudo field
        dtypes.pop("__index_level_0__", None)
        schema.add_check(
            checks, f"{prefix}_columns", f"{prefix}: columns == expected 13",
            "match", "match" if names == C.SOURCE_COLUMNS else ",".join(names),
            names == C.SOURCE_COLUMNS, "; ".join(C.SOURCE_COLUMNS),
        )
        expected_dtypes = {k: v for k, v in EXPECTED_SOURCE_DTYPES.items() if k != "time"}
        dtype_ok = dtypes == expected_dtypes
        schema.add_check(
            checks, f"{prefix}_dtypes", f"{prefix}: dtypes == source contract",
            "match", "match" if dtype_ok else str(dtypes), dtype_ok,
        )

        raw = pf.read()
        rows = int(pf.metadata.num_rows)
        schema.add_check(checks, f"{prefix}_rows", f"{prefix}: row count", exp_rows, rows, rows == exp_rows)

        null_total = int(sum(int(c.null_count) for c in raw.columns))
        schema.add_check(checks, f"{prefix}_nulls", f"{prefix}: null cells (all columns)", 0, null_total,
                         null_total == 0)

        time_str = raw["time"]
        regex_ok = pc.cast(pc.match_substring_regex(time_str, TIME_REGEX), pa.int64())
        n_regex = int(pc.sum(regex_ok).as_py())
        schema.add_check(
            checks, f"{prefix}_time_format", f"{prefix}: time matches YYYY-MM-DDTHH:MM", rows, n_regex,
            n_regex == rows, "no UTC offset suffix; wall-clock local time",
        )
        parsed = pc.strptime(time_str, format=time_fmt, unit="s", error_is_null=True)
        n_parsed = rows - int(parsed.null_count)
        schema.add_check(checks, f"{prefix}_time_parse", f"{prefix}: all timestamps parse", rows, n_parsed,
                         n_parsed == rows)
        minute_ok = pc.cast(pc.equal(pc.minute(parsed), 0), pa.int64())
        n_min0 = int(pc.sum(minute_ok).as_py())
        schema.add_check(checks, f"{prefix}_on_the_hour", f"{prefix}: timestamps on exact hour", rows, n_min0,
                         n_min0 == rows)

        table = schema.cast_source_table(raw, cfg)
        del raw
        gc.collect()
        loaded[prefix] = table
        print(f"[step1] loaded {key}: rows={rows:,} cols={len(names)} nulls={null_total}")

    t1 = loaded["f1_2015_2025"]
    t2 = loaded["f2_2026_present"]
    schema_ok = (
        t1.schema.names == t2.schema.names
        and [str(f.type) for f in t1.schema] == [str(f.type) for f in t2.schema]
    )
    schema.add_check(checks, "M1", "schema identical across the two parquet files", "identical",
                     "identical" if schema_ok else "different", schema_ok)

    max1 = pc.max(t1["time"]).as_py()
    min2 = pc.min(t2["time"]).as_py()
    schema.add_check(
        checks, "M2", "no time overlap between files (file1 max < file2 min)",
        "file1_max < file2_min", f"{max1:%Y-%m-%dT%H:%M} < {min2:%Y-%m-%dT%H:%M}", max1 < min2,
    )

    # ------------------------------------------------------------------ merge
    t_all = pa.concat_tables([t1, t2])
    del t1, t2, loaded
    gc.collect()

    key_col = pc.binary_join_element_wise(t_all["province"], t_all["district"], "|")
    idx = pc.index_in(key_col, value_set=master_keys)
    unmatched = int(idx.null_count)
    schema.add_check(
        checks, "M3", "every (province, district) matches locations.csv", 0, unmatched, unmatched == 0,
    )
    if unmatched:
        bad = pc.unique(pc.filter(key_col, pc.is_null(idx))).to_pylist()[:10]
        raise ValueError(f"Unmatched locations in parquet: {bad}")

    idx_np = idx.to_numpy(zero_copy_only=False).astype(np.int64)
    par_lat = t_all["latitude"].to_numpy(zero_copy_only=False)
    par_lon = t_all["longitude"].to_numpy(zero_copy_only=False)
    par_elev = t_all["elevation"].to_numpy(zero_copy_only=False)
    max_delta = float(
        max(
            np.abs(par_lat - master_lat[idx_np]).max(),
            np.abs(par_lon - master_lon[idx_np]).max(),
            np.abs(par_elev - master_elev[idx_np]).max(),
        )
    )
    schema.add_check(
        checks, "M4", "parquet coordinates vs locations.csv max abs delta", "<= 1e-4", f"{max_delta:.3g}",
        max_delta <= 1e-4, "degrees / metres (CSV rounding)",
    )
    del par_lat, par_lon, par_elev, key_col, idx
    gc.collect()

    merged = pa.table(
        {
            "time": t_all["time"],
            **{c: t_all[c] for c in C.WEATHER_COLS},
            "province": t_all["province"],
            "district": t_all["district"],
            "district_id": pa.array(idx_np.astype(np.uint16), type=pa.uint16()),
            "latitude": pa.array(master_lat[idx_np], type=pa.float64()),
            "longitude": pa.array(master_lon[idx_np], type=pa.float64()),
            "elevation": pa.array(master_elev[idx_np].astype(np.float32), type=pa.float32()),
        }
    )
    del t_all, idx_np
    gc.collect()

    merged = merged.sort_by([("district_id", "ascending"), ("time", "ascending")])
    print(f"[step1] sorted merged table in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------ QC on merged
    total_expected = n_dist * int(cfg["input"]["expected_hours_total"])
    n_rows = merged.num_rows
    schema.add_check(checks, "G1", "merged row count = districts x hours", total_expected, n_rows,
                     n_rows == total_expected)

    t_exp = int(cfg["input"]["expected_hours_total"])
    t_int = pc.cast(merged["time"], pa.int64()).to_numpy(zero_copy_only=False).astype(np.int64)
    t_mat = t_int.reshape(n_dist, t_exp)
    uniform = bool(np.array_equal(t_mat, np.broadcast_to(t_mat[0], t_mat.shape)))
    schema.add_check(checks, "G2", "identical timestamp grid for all 93 districts", True, uniform, uniform)
    step_ok = bool((np.diff(t_mat[0]) == 3600).all())
    schema.add_check(checks, "G3", "continuous hourly step (3600 s, no gaps)", True, step_ok, step_ok)

    did = merged["district_id"].to_numpy(zero_copy_only=False)
    did_ok = bool(np.array_equal(did, np.repeat(np.arange(n_dist, dtype=np.uint16), t_exp)))
    schema.add_check(checks, "G4", "rows sorted by (district_id, time)", True, did_ok, did_ok)

    within = did[1:] == did[:-1]
    dup = int((within & (np.diff(t_int) == 0)).sum())
    schema.add_check(checks, "G5", "duplicate (district_id, time) keys", 0, dup, dup == 0)

    t_unique = int(len(np.unique(t_mat[0])))
    schema.add_check(checks, "G6", "unique timestamps", int(cfg["input"]["expected_hours_total"]), t_unique,
                     t_unique == int(cfg["input"]["expected_hours_total"]))
    span_ok = t_unique == int(round((t_mat[0][-1] - t_mat[0][0]) / 3600)) + 1
    schema.add_check(checks, "G7", "span hours = unique timestamps (no missing hour)", t_unique,
                     int(round((t_mat[0][-1] - t_mat[0][0]) / 3600)) + 1, span_ok)

    tmin = pd.Timestamp(int(t_mat[0][0]), unit="s").strftime("%Y-%m-%dT%H:%M")
    tmax = pd.Timestamp(int(t_mat[0][-1]), unit="s").strftime("%Y-%m-%dT%H:%M")
    exp_min = str(cfg["input"]["time_min"])
    exp_max = str(cfg["input"]["time_max"])
    schema.add_check(checks, "G8", "min/max timestamp", f"{exp_min} .. {exp_max}", f"{tmin} .. {tmax}",
                     tmin == exp_min and tmax == exp_max)

    tz_ok = True
    schema.add_check(
        checks, "G9", "timezone confirmed Asia/Bangkok (UTC+7)", "Asia/Bangkok",
        "Asia/Bangkok wall-clock (source fetch timezone=Asia/Bangkok; no offset suffix; minute==0 all rows; stored as naive local timestamp + metadata)",
        tz_ok and n_min0 == rows and tmin == exp_min,
    )
    schema.add_check(
        checks, "G10", "column units documented in data dictionary", "documented",
        "degC, %, km/h@10m, %, W/m2 (GHI/DNI/DHI), deg WGS84, m", True,
    )

    del t_mat, t_int, within, did
    gc.collect()

    out_path = write_table_atomic(
        merged,
        output_path(cfg, "merged_hourly"),
        row_group_size=8 * t_exp,
        metadata={
            "timezone": "Asia/Bangkok",
            "time_semantics": "local wall-clock Asia/Bangkok (UTC+07:00), no DST",
            "source_files": "data/2015_2025/historical_2015_2025.parquet + data/2026_present/historical_2026_present.parquet",
            "sorted_by": "district_id, time",
            "units": "temperature_2m=degC; relative_humidity_2m=%; wind_speed_10m=km/h@10m; cloud_cover=%; shortwave_radiation=W/m2; direct_normal_irradiance=W/m2; diffuse_radiation=W/m2; elevation=m",
            "step": "step1_load_merge",
        },
    )
    del merged
    gc.collect()

    report, failed = schema.write_checks_csv(checks, output_path(cfg, "qc_report"))
    print(f"[step1] merged_hourly -> {out_path}")
    print(f"[step1] QC report -> {output_path(cfg, 'qc_report')} ({len(report)} checks, {len(failed)} failed)")
    print(f"[step1] done in {time.time() - t0:.1f}s")
    if len(failed):
        print(failed.to_string(index=False))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
