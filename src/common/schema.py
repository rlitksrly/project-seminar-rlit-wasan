"""Schema validation, locations master table, QC check records."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import columns as C
from .config import ROOT, input_path, output_path

LOCATION_COLUMNS = [
    "provinceNameEn",
    "provinceNameTh",
    "districtNameEn",
    "districtNameTh",
    "latitude",
    "longitude",
    "elevation",
]


def add_check(rows, check_id, check, expected, actual, passed, detail=""):
    rows.append(
        {
            "check_id": check_id,
            "check": check,
            "expected": str(expected),
            "actual": str(actual),
            "passed": bool(passed),
            "detail": str(detail),
        }
    )


def write_checks_csv(rows, path):
    df = pd.DataFrame(rows, columns=["check_id", "check", "expected", "actual", "passed", "detail"])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    failed = df[~df["passed"]]
    return df, failed


def load_locations(cfg: dict):
    """Read locations.csv (read-only), validate, and build the district master table.

    District ids are assigned by sorting (provinceNameEn, districtNameEn), so the
    mapping is deterministic across runs.
    """
    path = ROOT / cfg["paths"]["locations_csv"]
    loc = pd.read_csv(path, encoding="utf-8-sig")
    problems = []
    if list(loc.columns) != LOCATION_COLUMNS:
        problems.append(f"columns={list(loc.columns)}")
    if len(loc) != int(cfg["input"]["expected_districts"]):
        problems.append(f"rows={len(loc)}")
    if loc.isna().any().any():
        problems.append("nulls present")
    if loc["provinceNameEn"].nunique() != int(cfg["input"]["expected_provinces"]):
        problems.append(f"provinces={loc['provinceNameEn'].nunique()}")
    if loc.duplicated(subset=["provinceNameEn", "districtNameEn"]).any():
        problems.append("duplicate (province, district)")
    if problems:
        raise ValueError("locations.csv validation failed: " + "; ".join(problems))

    loc = loc.copy()
    loc["provinceNameEn"] = loc["provinceNameEn"].str.strip()
    loc["districtNameEn"] = loc["districtNameEn"].str.strip()
    loc = loc.sort_values(["provinceNameEn", "districtNameEn"], kind="mergesort").reset_index(drop=True)
    loc["district_id"] = np.arange(len(loc), dtype=np.int32)
    master = pd.DataFrame(
        {
            "district_id": loc["district_id"].astype(np.uint16),
            "province": loc["provinceNameEn"],
            "district": loc["districtNameEn"],
            "provinceNameTh": loc["provinceNameTh"],
            "districtNameTh": loc["districtNameTh"],
            "latitude": loc["latitude"].astype(np.float64),
            "longitude": loc["longitude"].astype(np.float64),
            "elevation": loc["elevation"].astype(np.float32),
        }
    )
    return loc, master


def write_location_master(master: pd.DataFrame, path: str | Path) -> Path:
    from .io_parquet import write_dataframe_atomic

    schema = pa.schema(
        [
            ("district_id", pa.uint16()),
            ("province", pa.string()),
            ("district", pa.string()),
            ("provinceNameTh", pa.string()),
            ("districtNameTh", pa.string()),
            ("latitude", pa.float64()),
            ("longitude", pa.float64()),
            ("elevation", pa.float32()),
        ]
    )
    return write_dataframe_atomic(
        master,
        path,
        schema=schema,
        metadata={"timezone": "Asia/Bangkok"},
    )


def cast_source_table(table: pa.Table, cfg: dict) -> pa.Table:
    """Cast one source parquet table to the pipeline's compact typed schema."""
    time_fmt = cfg["input"]["time_format"]
    time_str = table["time"]
    parsed = pc.strptime(time_str, format=time_fmt, unit="s", error_is_null=True)
    # Wall-clock local time (Asia/Bangkok, UTC+07:00) stored as naive timestamp[s].
    # Thailand has no DST; timezone is recorded in the parquet schema metadata.
    cols = {"time": pc.cast(parsed, pa.timestamp("s"))}
    for c in C.WEATHER_FLOAT:
        cols[c] = pc.cast(table[c], pa.float32())
    for c in C.WEATHER_INT:
        cols[c] = pc.cast(table[c], pa.int16())
    cols["province"] = pc.utf8_trim_whitespace(pc.cast(table["province"], pa.string()))
    cols["district"] = pc.utf8_trim_whitespace(pc.cast(table["district"], pa.string()))
    for c in ("latitude", "longitude"):
        cols[c] = pc.cast(table[c], pa.float64())
    cols["elevation"] = pc.cast(table["elevation"], pa.float32())
    schema = pa.schema(
        [
            ("time", pa.timestamp("s")),
            ("temperature_2m", pa.float32()),
            ("relative_humidity_2m", pa.int16()),
            ("wind_speed_10m", pa.float32()),
            ("cloud_cover", pa.int16()),
            ("shortwave_radiation", pa.float32()),
            ("direct_normal_irradiance", pa.float32()),
            ("diffuse_radiation", pa.float32()),
            ("province", pa.string()),
            ("district", pa.string()),
            ("latitude", pa.float64()),
            ("longitude", pa.float64()),
            ("elevation", pa.float32()),
        ]
    )
    return pa.Table.from_arrays([cols[f.name] for f in schema], schema=schema)
