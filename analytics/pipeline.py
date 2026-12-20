from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


DATA_START_DATE = pd.Timestamp("2020-01-01")
DATA_END_DATE = pd.Timestamp("2027-01-01")
TRAIN_START_DATE = DATA_START_DATE
TRAIN_END_DATE = pd.Timestamp("2025-01-01")
VALIDATION_START_DATE = TRAIN_END_DATE
VALIDATION_END_DATE = pd.Timestamp("2026-01-01")
TEST_START_DATE = VALIDATION_END_DATE
TEST_END_DATE = DATA_END_DATE

LOCATION_COLUMNS = ["province", "district"]
LOCATION_KEYS = [*LOCATION_COLUMNS]
HOURLY_COLUMNS = [
    "time",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
    "province",
    "district",
    "latitude",
    "longitude",
    "elevation",
]

DAILY_MODEL_COLUMNS = [
    "temperature_mean_c",
    "temperature_min_c",
    "temperature_max_c",
    "humidity_mean_pct",
    "wind_mean_10m_ms",
    "wind_max_10m_ms",
    "cloud_mean_pct",
    "solar_irradiation_mj_m2_day",
    "et0_fao56_mm_day",
    "latitude",
    "longitude",
    "elevation",
    "day_of_year_sin",
    "day_of_year_cos",
]

TARGET_COLUMNS = {
    "solar_irradiation_mj_m2_day": "solar_irradiation_mj_m2_day",
    "temperature_mean_c": "temperature_mean_c",
    "et0_fao56_mm_day": "et0_fao56_mm_day",
}

VOLATILITY_COLUMNS = [
    "solar_irradiation_mj_m2_day",
    "temperature_mean_c",
    "et0_fao56_mm_day",
]


def load_daily_data(input_paths: Path | Sequence[Path]) -> pd.DataFrame:
    """Aggregate 2020-2026 in batches from the historical and current files."""
    paths = [input_paths] if isinstance(input_paths, Path) else list(input_paths)
    if not paths:
        raise ValueError("At least one parquet input file is required.")
    missing_paths = [path for path in paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing analytics input file(s): "
            + ", ".join(str(path) for path in missing_paths)
        )

    dataset = ds.dataset([str(path) for path in paths], format="parquet")
    scanner = dataset.scanner(
        columns=HOURLY_COLUMNS,
        filter=(
            (ds.field("time") >= "2020-01-01T00:00")
            & (ds.field("time") < "2027-01-01T00:00")
        ),
        batch_size=200_000,
        use_threads=True,
    )
    group_columns = [*LOCATION_KEYS, "date"]
    partial_batches: list[pd.DataFrame] = []
    hourly_rows = 0
    for batch in scanner.to_batches():
        hourly = batch.to_pandas()
        if hourly.empty:
            continue
        hourly["time"] = pd.to_datetime(hourly["time"], errors="raise")
        hourly["date"] = hourly["time"].dt.floor("D")
        hourly_rows += len(hourly)
        partial_batches.append(
            hourly.groupby(group_columns, observed=True, sort=False)
            .agg(
                hour_count=("time", "size"),
                temperature_sum=("temperature_2m", "sum"),
                temperature_count=("temperature_2m", "count"),
                temperature_min_c=("temperature_2m", "min"),
                temperature_max_c=("temperature_2m", "max"),
                humidity_sum=("relative_humidity_2m", "sum"),
                humidity_count=("relative_humidity_2m", "count"),
                humidity_min_pct=("relative_humidity_2m", "min"),
                humidity_max_pct=("relative_humidity_2m", "max"),
                wind_sum=("wind_speed_10m", "sum"),
                wind_count=("wind_speed_10m", "count"),
                wind_max_10m_ms=("wind_speed_10m", "max"),
                cloud_sum=("cloud_cover", "sum"),
                cloud_count=("cloud_cover", "count"),
                solar_irradiation_wh_m2=("shortwave_radiation", "sum"),
                solar_count=("shortwave_radiation", "count"),
                latitude=("latitude", "first"),
                longitude=("longitude", "first"),
                elevation=("elevation", "first"),
            )
            .reset_index()
        )
        del hourly

    if not partial_batches:
        raise ValueError("No observations found for 2020-2026 in the input files.")
    partial_data = pd.concat(partial_batches, ignore_index=True)
    del partial_batches
    combined = (
        partial_data.groupby(group_columns, observed=True, sort=False)
        .agg(
            hour_count=("hour_count", "sum"),
            temperature_sum=("temperature_sum", "sum"),
            temperature_count=("temperature_count", "sum"),
            temperature_min_c=("temperature_min_c", "min"),
            temperature_max_c=("temperature_max_c", "max"),
            humidity_sum=("humidity_sum", "sum"),
            humidity_count=("humidity_count", "sum"),
            humidity_min_pct=("humidity_min_pct", "min"),
            humidity_max_pct=("humidity_max_pct", "max"),
            wind_sum=("wind_sum", "sum"),
            wind_count=("wind_count", "sum"),
            wind_max_10m_ms=("wind_max_10m_ms", "max"),
            cloud_sum=("cloud_sum", "sum"),
            cloud_count=("cloud_count", "sum"),
            solar_irradiation_wh_m2=("solar_irradiation_wh_m2", "sum"),
            solar_count=("solar_count", "sum"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            elevation=("elevation", "first"),
        )
        .reset_index()
    )
    del partial_data
    complete_mask = (
        (combined["hour_count"] == 24)
        & (combined["temperature_count"] == 24)
        & (combined["humidity_count"] == 24)
        & (combined["wind_count"] == 24)
        & (combined["cloud_count"] == 24)
        & (combined["solar_count"] == 24)
    )
    incomplete_days = int((~complete_mask).sum())
    if incomplete_days:
        print(f"Excluding {incomplete_days:,} days without 24 complete hourly rows.")
        combined = combined.loc[complete_mask].copy()
    if combined.empty:
        raise ValueError("No complete 24-hour days are available.")

    combined["temperature_mean_c"] = (
        combined["temperature_sum"] / combined["temperature_count"]
    )
    combined["humidity_mean_pct"] = (
        combined["humidity_sum"] / combined["humidity_count"]
    )
    combined["wind_mean_10m_ms"] = (
        combined["wind_sum"] / combined["wind_count"]
    )
    combined["cloud_mean_pct"] = (
        combined["cloud_sum"] / combined["cloud_count"]
    )
    daily = combined[
        [
            *group_columns,
            "hour_count",
            "temperature_mean_c",
            "temperature_min_c",
            "temperature_max_c",
            "humidity_mean_pct",
            "humidity_min_pct",
            "humidity_max_pct",
            "wind_mean_10m_ms",
            "wind_max_10m_ms",
            "cloud_mean_pct",
            "solar_irradiation_wh_m2",
            "latitude",
            "longitude",
            "elevation",
        ]
    ]
    print(f"Aggregated {hourly_rows:,} hourly rows in batches.")
    return _finalize_daily(daily)


def calculate_fao56_et0(daily: pd.DataFrame) -> pd.Series:
    """Estimate daily reference ET0 (mm/day) using FAO-56 Penman-Monteith."""
    temperature_mean = daily["temperature_mean_c"].to_numpy(dtype=np.float64)
    temperature_min = daily["temperature_min_c"].to_numpy(dtype=np.float64)
    temperature_max = daily["temperature_max_c"].to_numpy(dtype=np.float64)
    humidity_min = daily["humidity_min_pct"].to_numpy(dtype=np.float64)
    humidity_max = daily["humidity_max_pct"].to_numpy(dtype=np.float64)
    wind_10m = daily["wind_mean_10m_ms"].to_numpy(dtype=np.float64)
    solar_radiation = daily["solar_irradiation_mj_m2_day"].to_numpy(
        dtype=np.float64
    )
    latitude = np.deg2rad(daily["latitude"].to_numpy(dtype=np.float64))
    elevation = daily["elevation"].to_numpy(dtype=np.float64)
    day_of_year = pd.DatetimeIndex(daily["date"]).day_of_year.to_numpy()

    saturation_min = 0.6108 * np.exp(
        17.27 * temperature_min / (temperature_min + 237.3)
    )
    saturation_max = 0.6108 * np.exp(
        17.27 * temperature_max / (temperature_max + 237.3)
    )
    saturation_mean = 0.6108 * np.exp(
        17.27 * temperature_mean / (temperature_mean + 237.3)
    )
    saturation_vapor_pressure = (saturation_min + saturation_max) / 2
    actual_vapor_pressure = (
        saturation_min * humidity_max / 100
        + saturation_max * humidity_min / 100
    ) / 2
    slope = (
        4098
        * saturation_mean
        / np.square(temperature_mean + 237.3)
    )

    atmospheric_pressure = 101.3 * np.power(
        (293 - 0.0065 * elevation) / 293, 5.26
    )
    psychrometric_constant = 0.000665 * atmospheric_pressure
    wind_2m = wind_10m * 4.87 / np.log(67.8 * 10 - 5.42)

    inverse_distance = 1 + 0.033 * np.cos(
        2 * np.pi * day_of_year / 365
    )
    solar_declination = 0.409 * np.sin(
        2 * np.pi * day_of_year / 365 - 1.39
    )
    sunset_angle = np.arccos(
        np.clip(-np.tan(latitude) * np.tan(solar_declination), -1, 1)
    )
    extraterrestrial_radiation = (
        (24 * 60 / np.pi)
        * 0.0820
        * inverse_distance
        * (
            sunset_angle * np.sin(latitude) * np.sin(solar_declination)
            + np.cos(latitude)
            * np.cos(solar_declination)
            * np.sin(sunset_angle)
        )
    )
    clear_sky_radiation = (
        0.75 + 2e-5 * elevation
    ) * extraterrestrial_radiation
    radiation_ratio = np.divide(
        solar_radiation,
        clear_sky_radiation,
        out=np.zeros_like(solar_radiation),
        where=clear_sky_radiation > 0,
    )
    cloudiness_factor = np.clip(1.35 * radiation_ratio - 0.35, 0.05, 1)
    net_shortwave_radiation = 0.77 * solar_radiation
    net_longwave_radiation = (
        4.903e-9
        * (
            np.power(temperature_max + 273.16, 4)
            + np.power(temperature_min + 273.16, 4)
        )
        / 2
        * (0.34 - 0.14 * np.sqrt(np.maximum(actual_vapor_pressure, 0)))
        * cloudiness_factor
    )
    net_radiation = net_shortwave_radiation - net_longwave_radiation

    numerator = (
        0.408 * slope * net_radiation
        + psychrometric_constant
        * (900 / (temperature_mean + 273))
        * wind_2m
        * (saturation_vapor_pressure - actual_vapor_pressure)
    )
    denominator = slope + psychrometric_constant * (1 + 0.34 * wind_2m)
    et0 = np.maximum(numerator / denominator, 0)
    return pd.Series(et0, index=daily.index, name="et0_fao56_mm_day")


def _finalize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    incomplete_days = int((daily["hour_count"] != 24).sum())
    if incomplete_days:
        print(f"Excluding {incomplete_days:,} days without 24 hourly rows.")
        daily = daily.loc[daily["hour_count"] == 24].copy()
    if daily.empty:
        raise ValueError("No complete 24-hour days are available.")

    daily["solar_irradiation_mj_m2_day"] = (
        daily["solar_irradiation_wh_m2"] * 0.0036
    )
    daily["et0_fao56_mm_day"] = calculate_fao56_et0(daily)
    day_of_year = pd.DatetimeIndex(daily["date"]).day_of_year
    daily["day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    daily["day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    daily = daily.sort_values(
        [*LOCATION_KEYS, "date"], ignore_index=True
    )
    return daily


def build_daily_data(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate complete local days and derive FAO-56 reference ET0."""
    group_columns = [*LOCATION_KEYS, "date"]
    daily = (
        hourly.groupby(group_columns, observed=True, sort=False)
        .agg(
            hour_count=("time", "size"),
            temperature_mean_c=("temperature_2m", "mean"),
            temperature_min_c=("temperature_2m", "min"),
            temperature_max_c=("temperature_2m", "max"),
            humidity_mean_pct=("relative_humidity_2m", "mean"),
            humidity_min_pct=("relative_humidity_2m", "min"),
            humidity_max_pct=("relative_humidity_2m", "max"),
            wind_mean_10m_ms=("wind_speed_10m", "mean"),
            wind_max_10m_ms=("wind_speed_10m", "max"),
            cloud_mean_pct=("cloud_cover", "mean"),
            solar_irradiation_wh_m2=("shortwave_radiation", "sum"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            elevation=("elevation", "first"),
        )
        .reset_index()
    )
    return _finalize_daily(daily)


def add_volatility_score(daily: pd.DataFrame) -> pd.DataFrame:
    """Measure next-day changes relative to the preceding week's weather."""
    result = daily.copy()
    train_days = (
        (result["date"] >= TRAIN_START_DATE)
        & (result["date"] < TRAIN_END_DATE)
    )
    scales = result.loc[train_days, VOLATILITY_COLUMNS].std(ddof=0)
    scales = scales.mask(scales <= 0, 1.0)
    if scales.isna().any():
        raise ValueError("Cannot derive volatility scales from 2020-2024.")

    group = result.groupby(LOCATION_KEYS, observed=True, sort=False)
    changes = []
    for column in VOLATILITY_COLUMNS:
        previous_week_mean = group[column].transform(
            lambda values: values.shift(1).rolling(7, min_periods=7).mean()
        )
        changes.append(
            (result[column] - previous_week_mean).abs() / scales[column]
        )
    result["volatility_score"] = pd.concat(changes, axis=1).mean(axis=1)
    return result


def build_supervised_data(
    daily: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Build next-day targets from current and previous six days only."""
    if "volatility_score" not in daily:
        daily = add_volatility_score(daily)
    group = daily.groupby(LOCATION_KEYS, observed=True, sort=False)
    feature_values: dict[str, pd.Series] = {}
    feature_columns: list[str] = []

    for lag in range(7):
        for column in DAILY_MODEL_COLUMNS:
            feature_name = f"{column}_lag_{lag}"
            feature_values[feature_name] = group[column].shift(lag).astype(
                np.float32
            )
            feature_columns.append(feature_name)

    samples = pd.concat(
        [
            daily[[*LOCATION_KEYS, "date"]],
            pd.DataFrame(feature_values, index=daily.index),
        ],
        axis=1,
    )
    target_values: dict[str, pd.Series] = {
        "target_date": group["date"].shift(-1),
    }
    for target_name, source_column in TARGET_COLUMNS.items():
        target_values[f"target_{target_name}"] = group[source_column].shift(-1)
    target_values["target_volatility_score"] = group[
        "volatility_score"
    ].shift(-1)
    samples = pd.concat(
        [samples, pd.DataFrame(target_values, index=daily.index)],
        axis=1,
    )

    target_columns = [
        f"target_{name}" for name in TARGET_COLUMNS
    ] + ["target_volatility_score"]
    samples = samples.dropna(subset=[*feature_columns, *target_columns])
    samples = samples.loc[
        (samples["target_date"] >= DATA_START_DATE)
        & (samples["target_date"] < DATA_END_DATE)
    ].sort_values(
        ["target_date", *LOCATION_KEYS],
        ignore_index=True,
    )
    if samples.empty:
        raise ValueError("No supervised samples remain after feature generation.")
    return samples, feature_columns


def temporal_split(
    target_dates: pd.Series,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return chronological train, validation, and test masks by target year."""
    dates = pd.to_datetime(target_dates)
    train_mask = (dates >= TRAIN_START_DATE) & (dates < TRAIN_END_DATE)
    validation_mask = (dates >= VALIDATION_START_DATE) & (
        dates < VALIDATION_END_DATE
    )
    test_mask = (dates >= TEST_START_DATE) & (dates < TEST_END_DATE)
    return train_mask, validation_mask, test_mask
