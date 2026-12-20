#!/usr/bin/env python3
"""เปรียบเทียบโมเดลพยากรณ์รังสีแสงอาทิตย์ (shortwave_radiation) 3 โมเดล

ขั้นตอนการทำงาน
---------------
1. ตรวจสอบไฟล์ข้อมูลต้นฉบับ (อ่านเท่านั้น ไม่แก้ไขไฟล์ใน data/):
   - data/2015_2025/historical_2015_2025.parquet
   - data/2026_present/historical_2026_present.parquet
   - locations.csv
   แล้วเขียนสรุปเป็น results/data_summary.txt
2. นำข้อมูลทั้ง 2 ไฟล์ Parquet มาต่อกันและสร้างฟีเจอร์ (ไม่มีการสลับแถว)
3. แบ่งชุดข้อมูลตามลำดับเวลา (Temporal Split):
   - Train      2015-2024
   - Validation 2025   (ใช้เฉพาะเป็น early stopping ของ LightGBM/XGBoost)
   - Test       2026   (historical_2026_present.parquet)
4. เทรน Multiple Linear Regression (Baseline), LightGBM Regressor, XGBoost Regressor
   โดยใช้ฟีเจอร์ชุดเดียวกันทั้งหมด
5. ประเมิน MAE, RMSE, R2 บน Test Set -> results/model_comparison.csv
   และประเมินเฉพาะแถวกลางวัน (shortwave_radiation > 0) -> results/model_comparison_daytime.csv
6. วาดกราฟความละเอียดสูง -> results/model_comparison_bar.png, results/prediction_vs_actual.png

รัน:  python compare_models.py
"""

from __future__ import annotations

import gc
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

# --------------------------------------------------------------------------- #
# ค่าคงที่และการตั้งค่า
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent

PARQUET_2015_2025 = ROOT / "data" / "2015_2025" / "historical_2015_2025.parquet"
PARQUET_2026_PRESENT = ROOT / "data" / "2026_present" / "historical_2026_present.parquet"
LOCATIONS_CSV = ROOT / "locations.csv"

RESULTS_DIR = ROOT / "results"
DATA_SUMMARY_PATH = RESULTS_DIR / "data_summary.txt"
MODEL_CSV_PATH = RESULTS_DIR / "model_comparison.csv"
DAYTIME_CSV_PATH = RESULTS_DIR / "model_comparison_daytime.csv"
BAR_PNG_PATH = RESULTS_DIR / "model_comparison_bar.png"
LINE_PNG_PATH = RESULTS_DIR / "prediction_vs_actual.png"

TARGET = "shortwave_radiation"

# direct_normal_irradiance และ diffuse_radiation เป็นองค์ประกอบทางฟิสิกส์ของ
# shortwave_radiation โดยตรง จึงไม่นำมาเป็นฟีเจอร์เพื่อป้องกัน data leakage
LEAKY_COLUMNS = ("direct_normal_irradiance", "diffuse_radiation")

FEATURES = [
    "hour",
    "hour_sin",
    "hour_cos",
    "month",
    "doy_sin",
    "doy_cos",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloud_cover",
    "latitude",
    "longitude",
    "elevation",
]

# คอลัมน์ที่อ่านจาก Parquet เพื่อสร้างฟีเจอร์ (ไม่รวมคอลัมน์ที่ทำให้เกิด leakage)
SOURCE_COLUMNS = [
    "time",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloud_cover",
    TARGET,
    "latitude",
    "longitude",
    "elevation",
]

TRAIN_YEARS = (2015, 2024)
VAL_YEAR = 2025
TEST_YEAR = 2026

N_TEST_HOURS_FOR_PLOT = 168
DPI = 300
RANDOM_STATE = 42
N_THREADS = min(os.cpu_count() or 4, 16)
MAX_ROUNDS = 1500
EARLY_STOPPING_ROUNDS = 60

MODEL_LINEAR = "Multiple Linear Regression"
MODEL_LGBM = "LightGBM Regressor"
MODEL_XGB = "XGBoost Regressor"

MODEL_SHORT_NAMES = {
    MODEL_LINEAR: "Multiple Linear\nRegression (Baseline)",
    MODEL_LGBM: "LightGBM",
    MODEL_XGB: "XGBoost",
}
MODEL_COLORS = {
    MODEL_LINEAR: "#9aa5b1",
    MODEL_LGBM: "#2f6fdb",
    MODEL_XGB: "#e07b39",
}


# --------------------------------------------------------------------------- #
# 1) ตรวจสอบข้อมูลต้นฉบับ
# --------------------------------------------------------------------------- #
def _rel(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _fmt_float(value: float) -> str:
    return f"{value:,.4f}"


def summarize_parquet(path: Path) -> dict:
    """อ่านไฟล์ Parquet ครั้งเดียว แล้วสรุปโครงสร้างครบทุกคอลัมน์"""
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    n_rows = int(pf.metadata.num_rows)
    table = pf.read()

    info: dict = {
        "path": path,
        "rel_path": _rel(path),
        "size_mb": path.stat().st_size / (1024**2),
        "n_rows": n_rows,
        "n_cols": len(schema.names),
        "columns": [],
        "schema_sig": tuple((f.name, str(f.type)) for f in schema),
        "time_min": None,
        "time_max": None,
        "n_times": None,
        "years": {},
    }

    for field in schema:
        col = table.column(field.name)
        n_null = int(col.null_count)
        entry = {
            "name": field.name,
            "dtype": str(field.type),
            "non_null": n_rows - n_null,
            "null": n_null,
            "min": None,
            "max": None,
            "mean": None,
            "n_unique": None,
            "examples": None,
        }
        if pa.types.is_integer(field.type) or pa.types.is_floating(field.type):
            entry["min"] = pc.min(col).as_py()
            entry["max"] = pc.max(col).as_py()
            entry["mean"] = pc.mean(col).as_py()
        elif field.name == "time":
            entry["min"] = pc.min(col).as_py()
            entry["max"] = pc.max(col).as_py()
            entry["n_unique"] = int(pc.count_distinct(col).as_py())
            vc = pc.value_counts(pc.utf8_slice_codeunits(col, 0, 4))
            info["years"] = {d["values"].as_py(): d["counts"].as_py() for d in vc}
            info["time_min"] = entry["min"]
            info["time_max"] = entry["max"]
            info["n_times"] = entry["n_unique"]
        else:
            entry["n_unique"] = int(pc.count_distinct(col).as_py())
            uniq = pc.unique(col)
            entry["examples"] = [u.as_py() for u in uniq.slice(0, 12)]
        info["columns"].append(entry)

    first_ts = pd.Timestamp(info["time_min"])
    last_ts = pd.Timestamp(info["time_max"])
    info["expected_hours"] = int((last_ts - first_ts) / pd.Timedelta(hours=1)) + 1

    # ตรวจสอบโครงสร้าง panel: จำนวนชั่วโมงไม่ซ้ำต่ออำเภอ ต้องเท่ากับจำนวน timestamps ทั้งหมด
    # และผลรวมแถวต้องเท่ากับ จำนวนอำเภอ × จำนวนชั่วโมง -> ครบทุกชั่วโมงของทุกอำเภอ ไม่มีแถวซ้ำ
    grouped = table.group_by(["province", "district"]).aggregate([("time", "count_distinct")])
    per_loc_hours = grouped.column(grouped.column_names[-1]).to_pylist()
    info["n_locations"] = int(grouped.num_rows)
    info["min_hours_per_loc"] = int(min(per_loc_hours))
    info["max_hours_per_loc"] = int(max(per_loc_hours))
    info["balanced"] = (
        all(h == info["n_times"] for h in per_loc_hours)
        and n_rows == info["n_times"] * info["n_locations"]
    )
    del grouped, per_loc_hours

    # ตารางรายชื่อสถานที่ (province, district, lat, lon, elevation) แบบไม่ซ้ำ
    loc_tbl = table.select(["province", "district", "latitude", "longitude", "elevation"])
    loc_unique = loc_tbl.group_by(loc_tbl.column_names).aggregate([]).to_pandas()
    loc_unique = loc_unique.sort_values(["province", "district"]).reset_index(drop=True)
    info["location_table"] = loc_unique
    info["provinces"] = sorted(loc_unique["province"].unique().tolist())
    info["n_provinces"] = len(info["provinces"])
    info["n_districts"] = int(loc_unique["district"].nunique())
    del loc_tbl, table
    gc.collect()

    return info


def summarize_locations_csv(pq_location_table: pd.DataFrame, n_locations_parquet: int) -> dict:
    """สรุป locations.csv และเทียบรายชื่ออำเภอกับไฟล์ Parquet"""
    df = pd.read_csv(LOCATIONS_CSV)
    info: dict = {
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": list(df.columns),
        "nulls": {c: int(df[c].isna().sum()) for c in df.columns},
        "n_provinces": int(df["provinceNameEn"].nunique()),
        "n_districts": int(df["districtNameEn"].nunique()),
        "lat_min": float(df["latitude"].min()),
        "lat_max": float(df["latitude"].max()),
        "lon_min": float(df["longitude"].min()),
        "lon_max": float(df["longitude"].max()),
        "elev_min": float(df["elevation"].min()),
        "elev_max": float(df["elevation"].max()),
        "elev_mean": float(df["elevation"].mean()),
        "n_dups": int(df.duplicated(subset=["provinceNameEn", "districtNameEn"]).sum()),
    }

    csv_locs = df[["provinceNameEn", "districtNameEn", "latitude", "longitude", "elevation"]].copy()
    csv_locs.columns = ["province", "district", "latitude", "longitude", "elevation"]
    merged = csv_locs.merge(
        pq_location_table,
        on=["province", "district"],
        how="outer",
        suffixes=("_csv", "_pq"),
        indicator=True,
    )
    both = merged[merged["_merge"] == "both"]
    info["matched"] = int(len(both))
    info["n_locations_parquet"] = n_locations_parquet
    info["only_csv"] = merged.loc[merged["_merge"] == "left_only", ["province", "district"]].to_dict(
        "records"
    )
    info["only_parquet"] = merged.loc[
        merged["_merge"] == "right_only", ["province", "district"]
    ].to_dict("records")
    if len(both):
        info["max_dlat"] = float((both["latitude_csv"] - both["latitude_pq"]).abs().max())
        info["max_dlon"] = float((both["longitude_csv"] - both["longitude_pq"]).abs().max())
        info["max_delev"] = float((both["elevation_csv"] - both["elevation_pq"]).abs().max())
    else:
        info["max_dlat"] = info["max_dlon"] = info["max_delev"] = 0.0
    return info


def _write_parquet_section(add, idx: int, info: dict) -> None:
    bar = "-" * 100
    add(bar)
    add(f"[{idx}] {info['rel_path']}")
    add(bar)
    add(f"ขนาดไฟล์                            : {info['size_mb']:,.2f} MB")
    add(f"จำนวนแถว (rows)                      : {info['n_rows']:,}")
    add(f"จำนวนคอลัมน์ (columns)                : {info['n_cols']}")
    add(f"รายชื่อคอลัมน์                        : {', '.join(c['name'] for c in info['columns'])}")
    add(f"ช่วงวันที่ (time min - max)            : {info['time_min']}  ถึง  {info['time_max']}")
    add(f"จำนวน timestamps ไม่ซ้ำ               : {info['n_times']:,} ชั่วโมง")
    if info["n_times"] == info["expected_hours"]:
        time_note = "ครบทุกชั่วโมง ไม่มีช่องว่างของแกนเวลา"
    else:
        missing_h = info["expected_hours"] - info["n_times"]
        time_note = f"ไม่ครบ! ขาด {missing_h:,} ชั่วโมงจากที่คาดหวัง"
    add(
        f"ความครบถ้วนของแกนเวลา                 : คาดหวัง {info['expected_hours']:,} ชั่วโมง "
        f"จากช่วงวันที่ -> {time_note}"
    )
    add(
        f"สถานที่                              : {info['n_provinces']} จังหวัด, "
        f"{info['n_districts']} อำเภอ ({info['n_locations']} พิกัดไม่ซ้ำ)"
    )
    add(f"จังหวัด                              : {', '.join(info['provinces'])}")
    panel_note = (
        "ครบทุกชั่วโมงของทุกอำเภอ ไม่มีแถวซ้ำหรือแถวขาด"
        if info["balanced"]
        else "พบความไม่สมดุลของ panel (จำนวนชั่วโมงต่ออำเภอไม่เท่ากันหรือมีแถวซ้ำ)"
    )
    add(
        f"โครงสร้างแบบ panel                    : {info['n_locations']} อำเภอ × {info['n_times']:,} ชั่วโมง "
        f"= {info['n_locations'] * info['n_times']:,} แถว (แถวจริง {info['n_rows']:,}) -> {panel_note}"
    )
    add(
        f"จำนวนชั่วโมงไม่ซ้ำต่ออำเภอ (min-max)       : "
        f"{info['min_hours_per_loc']:,} - {info['max_hours_per_loc']:,}"
    )
    add("")
    add("Missing values:")
    total_missing = sum(c["null"] for c in info["columns"])
    if total_missing == 0:
        add("  ไม่พบ missing values ในคอลัมน์ใดเลย (0 แถว, 0.00% ของทุกคอลัมน์)")
    else:
        add(f"  พบ missing values รวม {total_missing:,} ค่า:")
        for c in info["columns"]:
            if c["null"]:
                add(f"    - {c['name']}: {c['null']:,} แถว ({100.0 * c['null'] / info['n_rows']:.2f}%)")
    add("")
    add("รายละเอียดคอลัมน์ (ชนิดข้อมูล, จำนวนค่าที่ไม่ใช่ missing, missing, ช่วงค่า):")

    header = (
        f"  {'#':>2}  {'column':<26} {'dtype':<13} {'non-null':>11} {'missing':>8} "
        f"{'missing%':>8}  {'min':<20} {'max':<20} {'mean'}"
    )
    add(header)
    add("  " + "-" * (len(header) - 2))
    for i, c in enumerate(info["columns"], 1):
        if c["name"] == "time":
            mn, mx, mean_s = str(c["min"]), str(c["max"]), "-"
        elif c["min"] is not None:
            if isinstance(c["min"], float):
                mn, mx, mean_s = _fmt_float(c["min"]), _fmt_float(c["max"]), _fmt_float(c["mean"])
            else:
                mn = f"{c['min']:,}"
                mx = f"{c['max']:,}"
                mean_s = _fmt_float(c["mean"])
        else:
            mn, mx, mean_s = "-", "-", "-"
        pct = 100.0 * c["null"] / info["n_rows"] if info["n_rows"] else 0.0
        add(
            f"  {i:>2}  {c['name']:<26} {c['dtype']:<13} {c['non_null']:>11,} {c['null']:>8,} "
            f"{pct:>7.2f}%  {mn:<20} {mx:<20} {mean_s}"
        )
    add("")
    add("คอลัมน์ข้อความ:")
    add(
        f"  - time: {info['n_times']:,} ค่าไม่ซ้ำ รูปแบบ YYYY-MM-DDTHH:MM "
        "(เวลาท้องถิ่น Asia/Bangkok, UTC+7 ตามสคริปต์ดึงข้อมูล)"
    )
    for c in info["columns"]:
        if c["name"] in ("time",) or c["n_unique"] is None:
            continue
        examples = ", ".join(str(e) for e in (c["examples"] or []))
        more = ", ..." if c["n_unique"] > len(c["examples"] or []) else ""
        add(f"  - {c['name']}: {c['n_unique']:,} ค่าไม่ซ้ำ (ตัวอย่าง: {examples}{more})")
    add("")
    add("จำนวนแถวรายปี (นับจากคอลัมน์ time):")
    for year, count in sorted(info["years"].items()):
        add(f"  {year}: {count:,}")
    add("")


def _write_locations_section(add, loc: dict) -> None:
    bar = "-" * 100
    add(bar)
    add(f"[3] {_rel(LOCATIONS_CSV)}")
    add(bar)
    add(f"จำนวนแถว                               : {loc['n_rows']:,}")
    add(f"จำนวนคอลัมน์                             : {loc['n_cols']} -> {', '.join(loc['columns'])}")
    add(f"จังหวัด (provinceNameEn)                  : {loc['n_provinces']} ค่าไม่ซ้ำ")
    add(f"อำเภอ (districtNameEn)                    : {loc['n_districts']} ค่าไม่ซ้ำ")
    add(f"ช่วง latitude                           : {loc['lat_min']:.4f} ถึง {loc['lat_max']:.4f}")
    add(f"ช่วง longitude                          : {loc['lon_min']:.4f} ถึง {loc['lon_max']:.4f}")
    add(
        f"ช่วง elevation (m)                      : {loc['elev_min']:,.1f} ถึง {loc['elev_max']:,.1f} "
        f"(เฉลี่ย {loc['elev_mean']:,.1f})"
    )
    add(f"แถวซ้ำ (provinceNameEn + districtNameEn)   : {loc['n_dups']}")
    add("Missing values:")
    total_missing = sum(loc["nulls"].values())
    if total_missing == 0:
        add("  ไม่พบ missing values ในคอลัมน์ใดเลย (0 แถว)")
    else:
        for col, n_null in loc["nulls"].items():
            if n_null:
                add(f"    - {col}: {n_null:,} แถว ({100.0 * n_null / loc['n_rows']:.2f}%)")
    add("")
    add("การเทียบรายชื่ออำเภอกับไฟล์ Parquet:")
    add(
        f"  - จับคู่ (province + district) ตรงกัน {loc['matched']}/{loc['n_rows']} แถว "
        f"(Parquet มี {loc['n_locations_parquet']} อำเภอ)"
    )
    if loc["only_csv"]:
        add(f"  - มีใน locations.csv แต่ไม่มีใน Parquet: {loc['only_csv']}")
    if loc["only_parquet"]:
        add(f"  - มีใน Parquet แต่ไม่มีใน locations.csv: {loc['only_parquet']}")
    add(
        "  - ค่าเบี่ยงเบนสูงสุดของพิกัดที่จับคู่ได้ (จากการปัดเศษทศนิยมใน CSV): "
        f"latitude {loc['max_dlat']:.6f}°, longitude {loc['max_dlon']:.6f}°, "
        f"elevation {loc['max_delev']:.2f} m"
    )
    add("")


def _write_cross_checks(add, f15: dict, f26: dict) -> None:
    bar = "-" * 100
    add(bar)
    add("[4] การตรวจสอบความสอดคล้องระหว่างไฟล์")
    add(bar)
    same_schema = f15["schema_sig"] == f26["schema_sig"]
    add(
        "โครงสร้างคอลัมน์ของ 2 ไฟล์ Parquet เหมือนกันทุกประการ : "
        + ("ใช่ (ชื่อและชนิดข้อมูลตรงกันทุกคอลัมน์)" if same_schema else "ไม่ใช่")
    )
    contiguous = (pd.Timestamp(f15["time_max"]) + pd.Timedelta(hours=1)) == pd.Timestamp(
        f26["time_min"]
    )
    add(
        f"ความต่อเนื่องของแกนเวลา: ไฟล์แรกสิ้นสุด {f15['time_max']} -> ไฟล์ที่สองเริ่ม {f26['time_min']} : "
        + ("ต่อเนื่องกันพอดี (ห่างกัน 1 ชั่วโมง)" if contiguous else "ไม่ต่อเนื่อง")
    )
    add(f"จำนวนแถวรวมเมื่อนำข้อมูลมาต่อกัน            : {f15['n_rows'] + f26['n_rows']:,} แถว")
    add(f"ช่วงวันที่รวมทั้งหมด                      : {f15['time_min']} ถึง {f26['time_max']}")

    def _rounded(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["latitude"] = out["latitude"].round(4)
        out["longitude"] = out["longitude"].round(4)
        out["elevation"] = out["elevation"].round(1)
        return out

    same_locs = _rounded(f15["location_table"]).equals(_rounded(f26["location_table"]))
    add(
        "ชุดสถานที่ (province, district, พิกัด, elevation) ใน 2 ไฟล์ตรงกัน : "
        + ("ใช่" if same_locs else "ไม่ใช่")
    )
    add("")
    add(bar)
    add("[5] หมายเหตุสำหรับการสร้างโมเดล")
    add(bar)
    add(f"ตัวแปรเป้าหมาย (target)                  : {TARGET} (W/m²)")
    add(f"ตัวแปรฟีเจอร์ ({len(FEATURES)} ตัว)                   : {', '.join(FEATURES)}")
    add("  - ฟีเจอร์เวลา: hour (0-23), month, hour_sin/hour_cos (รอบรายวัน), doy_sin/doy_cos (รอบรายปี)")
    add("  - ฟีเจอร์สภาพอากาศ ณ ชั่วโมงเดียวกัน: temperature_2m, relative_humidity_2m, wind_speed_10m, cloud_cover")
    add("  - ฟีเจอร์ตำแหน่งที่ตั้ง: latitude, longitude, elevation")
    add(
        f"  - ไม่ใช้ {', '.join(LEAKY_COLUMNS)} เป็นฟีเจอร์ "
        "เพราะเป็นองค์ประกอบทางฟิสิกส์ของ shortwave_radiation โดยตรง (data leakage)"
    )
    add("  - ไม่ใช้ province/district เป็นฟีเจอร์โดยตรง ตำแหน่งที่ตั้งถูกแทนด้วยพิกัดและความสูง")
    add("  - ข้อมูลเวลาเป็นเวลาท้องถิ่น Asia/Bangkok (UTC+7) ตามสคริปต์ดึงข้อมูล (fetch_*.py)")
    add("  - โมเดลใช้ค่าสภาพอากาศ ณ ชั่วโมงเดียวกับเป้าหมาย (same-hour inputs) ไม่ใช่การพยากรณ์ล่วงหน้า")
    add("  - การแบ่งข้อมูล: Train = 2015-2024, Validation = 2025, Test = 2026 (เรียงตามเวลาจริง ไม่สุ่มแถว)")
    add("")


def write_data_summary() -> dict:
    """เขียน results/data_summary.txt และคืนค่าสรุปย่อสำหรับพิมพ์ออกหน้าจอ"""
    f15 = summarize_parquet(PARQUET_2015_2025)
    f26 = summarize_parquet(PARQUET_2026_PRESENT)
    loc = summarize_locations_csv(f15["location_table"], f15["n_locations"])

    lines: list[str] = []
    add = lines.append
    add("=" * 100)
    add("สรุปโครงสร้างข้อมูลเบื้องต้น (Data Summary)")
    add(f"สร้างโดย: compare_models.py | วันที่: {datetime.now():%Y-%m-%d %H:%M:%S}")
    add("หมายเหตุ: สคริปต์อ่านไฟล์ต้นฉบับอย่างเดียว ไม่มีการแก้ไขไฟล์ในโฟลเดอร์ data/")
    add("=" * 100)
    add("")
    add("ไฟล์ที่ตรวจสอบ:")
    for i, path in enumerate((PARQUET_2015_2025, PARQUET_2026_PRESENT, LOCATIONS_CSV), 1):
        add(f"  {i}) {_rel(path)}")
    add("")
    _write_parquet_section(add, 1, f15)
    _write_parquet_section(add, 2, f26)
    _write_locations_section(add, loc)
    _write_cross_checks(add, f15, f26)
    add("=" * 100)
    add("จบสรุปโครงสร้างข้อมูล")
    add("=" * 100)

    DATA_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "f15": {k: f15[k] for k in ("n_rows", "n_cols", "time_min", "time_max", "n_times", "n_locations")},
        "f26": {k: f26[k] for k in ("n_rows", "n_cols", "time_min", "time_max", "n_times", "n_locations")},
        "loc_rows": loc["n_rows"],
        "loc_matched": loc["matched"],
    }


# --------------------------------------------------------------------------- #
# 2) โหลดข้อมูลและสร้างฟีเจอร์
# --------------------------------------------------------------------------- #
def load_engineered(path: Path) -> pd.DataFrame:
    """อ่าน Parquet หนึ่งไฟล์ แล้วสร้างคอลัมน์ฟีเจอร์ (float32) ที่ทุกโมเดลใช้ร่วมกัน"""
    table = pq.read_table(path, columns=SOURCE_COLUMNS)

    ts = pc.strptime(table.column("time"), format="%Y-%m-%dT%H:%M", unit="s")
    if ts.null_count:
        raise ValueError(f"พบ timestamp ที่แปลงไม่ได้ {ts.null_count:,} แถวใน {path}")
    ts_pd = ts.to_pandas()

    hour = ts_pd.dt.hour.to_numpy(dtype=np.float32)
    doy = ts_pd.dt.day_of_year.to_numpy(dtype=np.float32)

    frame = pd.DataFrame(
        {
            "time": ts_pd.to_numpy(),
            "year": ts_pd.dt.year.to_numpy(dtype=np.int16),
            "hour": hour.astype(np.int16),
            "month": ts_pd.dt.month.to_numpy(dtype=np.int8),
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0, dtype=np.float32),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0, dtype=np.float32),
            "doy_sin": np.sin(2.0 * np.pi * doy / 365.25, dtype=np.float32),
            "doy_cos": np.cos(2.0 * np.pi * doy / 365.25, dtype=np.float32),
        }
    )
    for name in (
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "cloud_cover",
        TARGET,
        "latitude",
        "longitude",
        "elevation",
    ):
        frame[name] = pc.cast(table.column(name), pa.float32()).to_numpy(zero_copy_only=False)

    del table, ts, ts_pd
    return frame[FEATURES + [TARGET, "year", "time"]]


# --------------------------------------------------------------------------- #
# 3) โมเดล
# --------------------------------------------------------------------------- #
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_linear_regression(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray
) -> dict:
    t0 = time.perf_counter()
    model = LinearRegression()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_val = model.predict(X_val)
    pred_test = model.predict(X_test)
    predict_seconds = time.perf_counter() - t0
    return {
        "name": MODEL_LINEAR,
        "pred_val": pred_val,
        "pred_test": pred_test,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "best_iteration": None,
    }


def train_lightgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
) -> dict:
    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 127,
        "min_data_in_leaf": 200,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "num_threads": N_THREADS,
        "seed": RANDOM_STATE,
        "force_col_wise": True,
        "verbose": -1,
    }
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=FEATURES)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain, feature_name=FEATURES)

    t0 = time.perf_counter()
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dval],
        valid_names=["validation"],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(period=100),
        ],
    )
    fit_seconds = time.perf_counter() - t0
    best_iteration = int(booster.best_iteration)

    t0 = time.perf_counter()
    pred_val = booster.predict(X_val, num_iteration=best_iteration)
    pred_test = booster.predict(X_test, num_iteration=best_iteration)
    predict_seconds = time.perf_counter() - t0

    del dtrain, dval, booster
    gc.collect()
    return {
        "name": MODEL_LGBM,
        "pred_val": pred_val,
        "pred_test": pred_test,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "best_iteration": best_iteration,
    }


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
) -> dict:
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "max_depth": 8,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.9,
        "min_child_weight": 20,
        "reg_lambda": 1.0,
        "max_bin": 256,
        "nthread": N_THREADS,
        "seed": RANDOM_STATE,
    }
    dtrain = xgb.QuantileDMatrix(X_train, label=y_train, feature_names=FEATURES)
    dval = xgb.QuantileDMatrix(X_val, label=y_val, ref=dtrain, feature_names=FEATURES)

    t0 = time.perf_counter()
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=MAX_ROUNDS,
        evals=[(dval, "validation")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False,
        callbacks=[xgb.callback.EvaluationMonitor(period=100)],
    )
    fit_seconds = time.perf_counter() - t0
    best_iteration = int(booster.best_iteration)
    del dtrain, dval
    gc.collect()

    t0 = time.perf_counter()
    dval_pred = xgb.DMatrix(X_val, feature_names=FEATURES)
    dtest = xgb.DMatrix(X_test, feature_names=FEATURES)
    pred_val = booster.predict(dval_pred, iteration_range=(0, best_iteration + 1))
    pred_test = booster.predict(dtest, iteration_range=(0, best_iteration + 1))
    predict_seconds = time.perf_counter() - t0

    del dval_pred, dtest, booster
    gc.collect()
    return {
        "name": MODEL_XGB,
        "pred_val": pred_val,
        "pred_test": pred_test,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "best_iteration": best_iteration,
    }


# --------------------------------------------------------------------------- #
# 4) กราฟ
# --------------------------------------------------------------------------- #
def plot_metric_bars(comp: pd.DataFrame, comp_day: pd.DataFrame, out_path: Path) -> None:
    """กราฟแท่ง 3 แผง (MAE, RMSE, R²) แต่ละโมเดลมี 2 แท่ง: Test Set เต็มชุด และ daytime-only"""
    panels = [
        ("MAE", "MAE  (W/m², lower is better)", "{:.2f}"),
        ("RMSE", "RMSE  (W/m², lower is better)", "{:.2f}"),
        ("R2", "R²  (higher is better)", "{:.4f}"),
    ]
    models = comp["model"].tolist()
    colors = [MODEL_COLORS.get(m, "#777777") for m in models]
    short_labels = [MODEL_SHORT_NAMES.get(m, m) for m in models]
    day_by_model = comp_day.set_index("model").loc[models]

    n_day_rows = int(comp_day["n_test_rows"].iloc[0])
    day_share_pct = float(comp_day["share_of_test_pct"].iloc[0])
    n_all_rows = int(round(n_day_rows / (day_share_pct / 100.0)))

    x = np.arange(len(models))
    width = 0.36
    gap = 0.02

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.6), dpi=DPI)
    for ax, (col, title, fmt) in zip(axes, panels):
        full_vals = comp[col].to_numpy(dtype=float)
        day_vals = day_by_model[col].to_numpy(dtype=float)
        ax.bar(
            x - width / 2 - gap / 2,
            full_vals,
            width,
            color=colors,
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.bar(
            x + width / 2 + gap / 2,
            day_vals,
            width,
            color=[to_rgba(c, 0.35) for c in colors],
            edgecolor=colors,
            hatch="///",
            linewidth=0.9,
            zorder=3,
        )
        top = float(max(full_vals.max(), day_vals.max()))
        if col == "R2":
            ax.set_ylim(0.0, 1.08)
            offset = 0.015
        else:
            ax.set_ylim(0.0, top * 1.2)
            offset = top * 0.018
        for xpos, value in list(zip(x - width / 2 - gap / 2, full_vals)) + list(
            zip(x + width / 2 + gap / 2, day_vals)
        ):
            ax.text(
                xpos,
                value + offset,
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#222222",
            )
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12)
        ax.set_xticks(x, short_labels, fontsize=10)
        ax.grid(axis="y", alpha=0.3, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    legend_handles = [
        Patch(
            facecolor="#666666",
            edgecolor="#666666",
            label=f"All test rows — full test set (n = {n_all_rows:,})",
        ),
        Patch(
            facecolor=to_rgba("#666666", 0.35),
            edgecolor="#666666",
            hatch="///",
            label=(
                f"Daytime only — shortwave_radiation > 0 "
                f"(n = {n_day_rows:,}, {day_share_pct:.1f}% of test)"
            ),
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=2,
        frameon=False,
        fontsize=10.5,
    )
    fig.suptitle(
        "Test Set Performance Comparison (2026) — Target: shortwave_radiation (W/m²)",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.012,
        "Bar colour = model:  grey = Multiple Linear Regression (Baseline)  ·  blue = LightGBM  ·  "
        "orange = XGBoost\n"
        "Train 2015–2024  ·  Validation 2025 (early stopping only)  ·  "
        "Test 1 Jan – 19 Dec 2026  ·  93 districts × 8,472 hours",
        ha="center",
        va="bottom",
        fontsize=9.5,
        color="#555555",
        linespacing=1.5,
    )
    fig.tight_layout(rect=(0.0, 0.075, 1.0, 0.885))
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_prediction_vs_actual(
    test_times: np.ndarray,
    y_test: np.ndarray,
    predictions: dict[str, np.ndarray],
    comp: pd.DataFrame,
    out_path: Path,
    n_hours: int = N_TEST_HOURS_FOR_PLOT,
) -> dict:
    """กราฟเส้นค่าจริงเทียบค่าพยากรณ์ n_hours ชั่วโมงแรกของ Test Set (ค่าเฉลี่ยรายชั่วโมงของทุกอำเภอ)
    พร้อมแผงล่างแสดงค่าความคลาดเคลื่อน (predicted - actual) เพื่อแยกความต่างของแต่ละโมเดล"""
    unique_hours = np.unique(test_times)  # เรียงตามเวลาอยู่แล้ว
    if len(unique_hours) < n_hours:
        n_hours = len(unique_hours)
    first_hours = unique_hours[:n_hours]
    mask = np.isin(test_times, first_hours)

    frame = pd.DataFrame(
        {
            "time": pd.to_datetime(test_times[mask]),
            "Actual": y_test[mask].astype(np.float64),
        }
    )
    for name, pred in predictions.items():
        frame[name] = pred[mask].astype(np.float64)
    hourly = frame.groupby("time", sort=True).mean()

    linestyles = {
        MODEL_LINEAR: (0, (4, 2)),
        MODEL_LGBM: "-",
        MODEL_XGB: (0, (2.5, 1.5)),
    }

    fig, (ax, ax_err) = plt.subplots(
        2,
        1,
        figsize=(16, 8.8),
        dpi=DPI,
        sharex=True,
        gridspec_kw={"height_ratios": [2.3, 1.0], "hspace": 0.14},
    )

    # แผงบน: ค่าจริง (เส้นดำหนา) เทียบค่าพยากรณ์ (เส้นสีบางกว่า วาดทับ)
    ax.plot(
        hourly.index,
        hourly["Actual"],
        color="#111111",
        linewidth=3.2,
        label="Actual (observed)",
        zorder=3,
        solid_capstyle="round",
    )
    rmse_by_model = dict(zip(comp["model"], comp["RMSE"]))
    for name in predictions:
        short = MODEL_SHORT_NAMES.get(name, name).replace("\n", " ")
        ax.plot(
            hourly.index,
            hourly[name],
            color=MODEL_COLORS.get(name, "#777777"),
            linewidth=1.6,
            linestyle=linestyles.get(name, "-"),
            label=f"{short}  (RMSE {rmse_by_model[name]:.1f})",
            zorder=5,
        )
        ax_err.plot(
            hourly.index,
            hourly[name] - hourly["Actual"],
            color=MODEL_COLORS.get(name, "#777777"),
            linewidth=1.4,
            linestyle=linestyles.get(name, "-"),
            zorder=4,
        )

    top = float(hourly[["Actual", *predictions.keys()]].to_numpy().max()) * 1.08
    ax.set_ylim(-25.0, top)
    ax.set_ylabel("Shortwave radiation (W/m²)", fontsize=11)
    ax.set_title(
        "Predicted vs Actual Hourly Shortwave Radiation — First 168 Hours of Test Set "
        "(1–7 Jan 2026)",
        fontsize=14,
        fontweight="bold",
        pad=30,
    )
    ax.text(
        0.0,
        1.012,
        "Hourly mean across all 93 districts (93 districts × 168 hours = 15,624 rows)",
        transform=ax.transAxes,
        fontsize=9.5,
        color="#555555",
    )
    ax.grid(True, which="major", alpha=0.3, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # แผงล่าง: ค่าความคลาดเคลื่อน = predicted - actual
    ax_err.axhline(0.0, color="#111111", linewidth=1.3, zorder=3)
    err_abs = float(
        max(abs(hourly[name] - hourly["Actual"]).max() for name in predictions)
    )
    ax_err.set_ylim(-err_abs * 1.25, err_abs * 1.25)
    ax_err.set_ylabel("Predicted − Actual\n(W/m²)", fontsize=10.5)
    ax_err.text(
        0.005,
        0.95,
        "Prediction error = predicted − actual (hourly mean across districts; 0 = perfect)",
        transform=ax_err.transAxes,
        va="top",
        fontsize=9.5,
        color="#555555",
    )
    ax_err.set_xlabel("Local time (Asia/Bangkok, UTC+7)", fontsize=11)
    ax_err.set_xlim(hourly.index[0], hourly.index[-1])
    ax_err.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax_err.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax_err.grid(True, which="major", alpha=0.3, linestyle="-", zorder=0)
    ax_err.set_axisbelow(True)
    for side in ("top", "right"):
        ax_err.spines[side].set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    ax_err.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.36),
        ncol=4,
        frameon=False,
        fontsize=10.5,
    )
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "n_hours": int(len(hourly)),
        "start": str(hourly.index[0]),
        "end": str(hourly.index[-1]),
        "rows": int(mask.sum()),
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("compare_models.py | เปรียบเทียบ MLR / LightGBM / XGBoost สำหรับ shortwave_radiation")
    print("=" * 78)

    # 1) ตรวจสอบข้อมูล -------------------------------------------------------
    print("\n[1/6] ตรวจสอบข้อมูลต้นฉบับ (อ่านเท่านั้น) -> results/data_summary.txt")
    brief = write_data_summary()
    for key in ("f15", "f26"):
        b = brief[key]
        print(
            f"  - {b['n_rows']:,} แถว × {b['n_cols']} คอลัมน์ | {b['time_min']} .. {b['time_max']} "
            f"| {b['n_times']:,} ชั่วโมง | {b['n_locations']} อำเภอ"
        )
    print(f"  - locations.csv: {brief['loc_rows']} แถว, จับคู่อำเภอกับ Parquet ได้ {brief['loc_matched']}")
    print(f"  เขียนไฟล์: {_rel(DATA_SUMMARY_PATH)}")

    # 2) โหลดและสร้างฟีเจอร์ ---------------------------------------------------
    print("\n[2/6] โหลดข้อมูลทั้ง 2 ไฟล์ ต่อกัน และสร้างฟีเจอร์")
    t0 = time.perf_counter()
    frames = [load_engineered(PARQUET_2015_2025), load_engineered(PARQUET_2026_PRESENT)]
    all_df = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    X = all_df[FEATURES].to_numpy(dtype=np.float32)
    y = all_df[TARGET].to_numpy(dtype=np.float32)
    year = all_df["year"].to_numpy()
    times = all_df["time"].to_numpy().astype("datetime64[s]")
    del all_df
    gc.collect()
    print(f"  รวม {len(y):,} แถว, {len(FEATURES)} ฟีเจอร์: {', '.join(FEATURES)}")
    print(f"  ใช้เวลาโหลด/สร้างฟีเจอร์ {time.perf_counter() - t0:,.1f} วินาที")

    # 3) Temporal split (ไม่สุ่มสลับแถว) --------------------------------------
    print("\n[3/6] แบ่งชุดข้อมูลตามลำดับเวลา (Temporal Split, ไม่สุ่มแถว)")
    train_mask = (year >= TRAIN_YEARS[0]) & (year <= TRAIN_YEARS[1])
    val_mask = year == VAL_YEAR
    test_mask = year == TEST_YEAR

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_val = X[val_mask]
    y_val = y[val_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]
    test_times = times[test_mask]
    split_time_ranges = {
        "Train": (str(times[train_mask].min()), str(times[train_mask].max())),
        "Validation": (str(times[val_mask].min()), str(times[val_mask].max())),
        "Test": (str(test_times.min()), str(test_times.max())),
    }
    del X, y, year, times, train_mask, val_mask, test_mask
    gc.collect()

    for split_name, n_rows_split in (
        ("Train", len(y_train)),
        ("Validation", len(y_val)),
        ("Test", len(y_test)),
    ):
        ts_min, ts_max = split_time_ranges[split_name]
        print(f"  {split_name:<10} n = {n_rows_split:>10,}   ช่วงเวลา: {ts_min} .. {ts_max}")
    print(
        f"  Train={TRAIN_YEARS[0]}-{TRAIN_YEARS[1]} | Validation={VAL_YEAR} (early stopping) | "
        f"Test={TEST_YEAR} (historical_2026_present.parquet)"
    )
    assert len(y_train) > 0 and len(y_val) > 0 and len(y_test) > 0
    # ยืนยันว่า Test Set มาจากไฟล์ 2026 เท่านั้น
    assert set(pd.DatetimeIndex(test_times).year.unique().tolist()) == {TEST_YEAR}

    # 4) เทรนและประเมินโมเดล ---------------------------------------------------
    print("\n[4/6] เทรนและประเมินโมเดล (Test Set)")
    # นิยาม "กลางวัน" (daytime-only): แถวที่รังสีแสงอาทิตย์ตกถึงพื้นจริง คือ shortwave_radiation > 0
    # แถวกลางคืน (ค่า = 0) มีราว 47% ของข้อมูลและทุกโมเดลทำนายได้แม่นอยู่แล้ว จึงตัดออกเพื่อวัดฝีมือจริงในเวลากลางวัน
    day_val_mask = y_val > 0
    day_test_mask = y_test > 0
    night_share = float((y_test == 0).mean() * 100.0)
    print(
        f"  แถวกลางวัน (target > 0): Validation {int(day_val_mask.sum()):,} แถว "
        f"({day_val_mask.mean() * 100:.2f}%) | Test {int(day_test_mask.sum()):,} แถว "
        f"({day_test_mask.mean() * 100:.2f}%)"
    )
    results: list[dict] = []
    runners = [
        ("Multiple Linear Regression (Baseline)", lambda: train_linear_regression(X_train, y_train, X_val, X_test)),
        ("LightGBM Regressor", lambda: train_lightgbm(X_train, y_train, X_val, y_val, X_test)),
        ("XGBoost Regressor", lambda: train_xgboost(X_train, y_train, X_val, y_val, X_test)),
    ]
    for label, runner in runners:
        print(f"\n  >>> {label}")
        res = runner()
        # shortwave_radiation ไม่มีค่าติดลบ -> clip ค่าพยากรณ์ที่ต่ำกว่า 0 ทุกโมเดลเหมือนกัน
        res["pred_val"] = np.clip(res["pred_val"], 0.0, None).astype(np.float32)
        res["pred_test"] = np.clip(res["pred_test"], 0.0, None).astype(np.float32)
        res["val_metrics"] = regression_metrics(y_val, res["pred_val"])
        res["test_metrics"] = regression_metrics(y_test, res["pred_test"])
        res["val_day_metrics"] = regression_metrics(y_val[day_val_mask], res["pred_val"][day_val_mask])
        res["test_day_metrics"] = regression_metrics(y_test[day_test_mask], res["pred_test"][day_test_mask])
        mv, mt = res["val_metrics"], res["test_metrics"]
        mdv, mdt = res["val_day_metrics"], res["test_day_metrics"]
        print(
            f"  Validation ({VAL_YEAR}): MAE={mv['mae']:.4f}  RMSE={mv['rmse']:.4f}  R2={mv['r2']:.4f}"
        )
        print(
            f"  Test ({TEST_YEAR})       : MAE={mt['mae']:.4f}  RMSE={mt['rmse']:.4f}  R2={mt['r2']:.4f}"
        )
        print(
            f"  Test daytime only : MAE={mdt['mae']:.4f}  RMSE={mdt['rmse']:.4f}  R2={mdt['r2']:.4f}"
            f"  (val daytime R2={mdv['r2']:.4f})"
        )
        print(
            f"  fit {res['fit_seconds']:,.1f}s | predict {res['predict_seconds']:,.1f}s | "
            f"best_iteration={res['best_iteration']}"
        )
        results.append(res)
        gc.collect()

    # 5) บันทึก CSV ------------------------------------------------------------
    print("\n[5/6] บันทึกผลการเปรียบเทียบ -> results/model_comparison.csv")
    records = []
    for res in results:
        mv, mt = res["val_metrics"], res["test_metrics"]
        records.append(
            {
                "model": res["name"],
                "MAE": round(mt["mae"], 4),
                "RMSE": round(mt["rmse"], 4),
                "R2": round(mt["r2"], 4),
                "val_MAE": round(mv["mae"], 4),
                "val_RMSE": round(mv["rmse"], 4),
                "val_R2": round(mv["r2"], 4),
                "train_seconds": round(res["fit_seconds"], 2),
                "predict_seconds": round(res["predict_seconds"], 2),
                "best_iteration": res["best_iteration"] if res["best_iteration"] is not None else "",
                "n_features": len(FEATURES),
            }
        )
    comp = pd.DataFrame(records)
    comp.to_csv(MODEL_CSV_PATH, index=False, encoding="utf-8")
    print(comp[["model", "MAE", "RMSE", "R2", "val_RMSE", "val_R2", "train_seconds", "best_iteration"]].to_string(index=False))

    # ตาราง daytime-only metrics (เฉพาะแถวที่ shortwave_radiation > 0)
    day_records = []
    for res in results:
        mdv, mdt = res["val_day_metrics"], res["test_day_metrics"]
        day_records.append(
            {
                "model": res["name"],
                "subset": "daytime (shortwave_radiation > 0)",
                "n_test_rows": int(day_test_mask.sum()),
                "share_of_test_pct": round(float(day_test_mask.mean() * 100.0), 2),
                "MAE": round(mdt["mae"], 4),
                "RMSE": round(mdt["rmse"], 4),
                "R2": round(mdt["r2"], 4),
                "val_MAE": round(mdv["mae"], 4),
                "val_RMSE": round(mdv["rmse"], 4),
                "val_R2": round(mdv["r2"], 4),
            }
        )
    comp_day = pd.DataFrame(day_records)
    comp_day.to_csv(DAYTIME_CSV_PATH, index=False, encoding="utf-8")
    print(f"\n  ตาราง daytime-only metrics (เฉพาะแถว shortwave_radiation > 0) -> {_rel(DAYTIME_CSV_PATH)}")
    print(
        f"  n = {int(day_test_mask.sum()):,} แถว = {day_test_mask.mean() * 100:.2f}% ของ Test "
        f"(ตัดแถวกลางคืน {night_share:.2f}% ออก)"
    )
    print(comp_day[["model", "MAE", "RMSE", "R2", "val_MAE", "val_RMSE", "val_R2"]].to_string(index=False))

    # 6) กราฟ ------------------------------------------------------------------
    print("\n[6/6] สร้างกราฟเปรียบเทียบ (DPI 300)")
    plot_metric_bars(comp, comp_day, BAR_PNG_PATH)
    print(f"  เขียนไฟล์: {_rel(BAR_PNG_PATH)}")

    predictions = {res["name"]: res["pred_test"] for res in results}
    line_info = plot_prediction_vs_actual(test_times, y_test, predictions, comp, LINE_PNG_PATH)
    print(f"  เขียนไฟล์: {_rel(LINE_PNG_PATH)}")
    print(
        f"  กราฟเส้น: {line_info['n_hours']} ชั่วโมง ({line_info['start']} .. {line_info['end']}), "
        f"{line_info['rows']:,} แถว (ค่าเฉลี่ยรายชั่วโมงของ 93 อำเภอ)"
    )

    # สรุปผล -------------------------------------------------------------------
    best = min(records, key=lambda r: r["RMSE"])
    baseline = next(r for r in records if r["model"] == MODEL_LINEAR)
    gain_vs_baseline = 100.0 * (baseline["RMSE"] - best["RMSE"]) / baseline["RMSE"]
    test_mean = float(y_test.mean())

    print("\n" + "=" * 78)
    print(f"สรุปผลบน Test Set (ปี {TEST_YEAR}, {len(y_test):,} แถว)")
    print("=" * 78)
    for rec in sorted(records, key=lambda r: r["RMSE"]):
        print(
            f"  {rec['model']:<28} MAE={rec['MAE']:>8.4f}  RMSE={rec['RMSE']:>8.4f}  "
            f"R2={rec['R2']:>7.4f}  (val_R2={rec['val_R2']:.4f})"
        )
    print(
        f"\n  ตาราง daytime-only (เฉพาะแถว shortwave_radiation > 0, n={int(day_test_mask.sum()):,} แถว "
        f"= {day_test_mask.mean() * 100:.2f}% ของ Test):"
    )
    for rec in sorted(day_records, key=lambda r: r["RMSE"]):
        print(
            f"  {rec['model']:<28} MAE={rec['MAE']:>8.4f}  RMSE={rec['RMSE']:>8.4f}  "
            f"R2={rec['R2']:>7.4f}  (val_day_R2={rec['val_R2']:.4f})"
        )
    print(f"\n  โมเดลที่แม่นยำที่สุด (RMSE ต่ำสุด): {best['model']}")
    print(f"    - RMSE ลดลง {gain_vs_baseline:.2f}% เมื่อเทียบกับ Multiple Linear Regression (Baseline)")
    print(f"    - ค่าเฉลี่ย shortwave_radiation ใน Test: {test_mean:.2f} W/m²")
    print(
        f"    - สัดส่วนแถวใน Test ที่เป็นเวลากลางคืน (shortwave_radiation = 0): {night_share:.2f}%"
    )
    print("\nเสร็จสมบูรณ์: ผลลัพธ์ทั้งหมดอยู่ในโฟลเดอร์ results/")


if __name__ == "__main__":
    main()
