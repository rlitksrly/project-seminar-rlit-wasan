"""Column contracts shared by Steps 1-3."""
from __future__ import annotations

WEATHER_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
]
WEATHER_FLOAT = [
    "temperature_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
]
WEATHER_INT = ["relative_humidity_2m", "cloud_cover"]
SOURCE_COLUMNS = ["time", *WEATHER_COLS, "province", "district", "latitude", "longitude", "elevation"]

# Step 2 hourly output (physics / spatial columns; time and district_id are identity columns)
PHYSICS_AND_RAW_COLS = [
    *WEATHER_COLS,
    "ghi_ext",
    "poa",
    "t_cell",
    "p_pv",
    "ramp_pv",
    "nbr_cloud_lag1",
    "nbr_cloud_lag2",
    "nbr_wind_lag1",
    "nbr_wind_lag2",
    "cloud_minus_nbr",
    "wind_minus_nbr",
    "et0_h",
    "vpd_kpa",
    "et0_24h",
    "heat_index",
    "cdh_hour",
    "cdh_24h",
    "kt_hour",
    "is_day",
]
HOURLY_DATA_COLS = list(PHYSICS_AND_RAW_COLS)

DAILY_DATA_COLS = [
    "et0_day",
    "t_mean",
    "t_max",
    "t_min",
    "rh_mean",
    "wind_mean",
    "cloud_mean",
    "ghi_sum",
    "ghi_ext_sum",
    "kt_day",
    "kt_class",
    "heat_index_max",
    "cdh_day",
    "drought_7d",
    "drought_30d",
    "drought_90d",
]

CYCLIC_COLS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "month_sin", "month_cos"]
STATIC_COLS = ["latitude", "longitude", "elevation"]
CATEGORICAL_FEATURES = ["district_id"]

# Hourly targets: output target column -> source column evaluated at t + H
HOURLY_TARGET_SOURCES = {
    "target_p_pv": "p_pv",
    "target_cloud_cover": "cloud_cover",
    "target_wind_speed_10m": "wind_speed_10m",
    "target_et0_h": "et0_h",
    "target_et0_24h": "et0_24h",
    "target_cdh_hour": "cdh_hour",
    "target_heat_index": "heat_index",
    "target_ramp_pv": "ramp_pv",
}
# Primary target per module (Module 5 is the classification / anomaly module)
PRIMARY_HOURLY_TARGETS = {
    "module1_solar": "target_p_pv",
    "module2_microclimate": "target_cloud_cover",
    "module3_agriculture": "target_et0_h",
    "module4_cooling": "target_cdh_hour",
}
SECONDARY_HOURLY_TARGETS = {
    "module1_solar": ["target_ramp_pv"],
    "module2_microclimate": ["target_wind_speed_10m"],
    "module3_agriculture": ["target_et0_24h"],
    "module4_cooling": ["target_heat_index"],
}

DAILY_MODEL_FEATURES = [
    "t_mean",
    "t_max",
    "t_min",
    "rh_mean",
    "wind_mean",
    "cloud_mean",
    "et0_day",
    "cdh_day",
    "heat_index_max",
    "kt_day",
    "drought_7d",
    "drought_30d",
    "drought_90d",
]
DAILY_TARGETS = {
    "target_kt_class": "kt_class",
    "target_drought_30d": "drought_30d",
}
CLASS_NAMES = ["Cloudy", "Partly", "Clear"]


def lag_feature_names(drivers: list[str], lags: list[int]) -> list[str]:
    return [f"{d}_lag{int(l)}" for d in drivers for l in lags]


def rolling_feature_names(drivers: list[str], windows: list[int], stats: list[str]) -> list[str]:
    return [f"{d}_roll{int(w)}_{s}" for d in drivers for w in windows for s in stats]


def hourly_feature_columns(cfg: dict) -> list[str]:
    """Ordered feature list of the hourly model matrix (before targets)."""
    feats = list(HOURLY_DATA_COLS)
    feats += lag_feature_names(cfg["features"]["lag_drivers"], cfg["features"]["lag_hours"])
    feats += rolling_feature_names(
        cfg["features"]["rolling_drivers"],
        cfg["features"]["rolling_windows_hours"],
        cfg["features"]["rolling_stats"],
    )
    feats += list(CYCLIC_COLS)
    feats += list(STATIC_COLS)
    feats += list(CATEGORICAL_FEATURES)
    return feats


def daily_feature_columns() -> list[str]:
    return list(DAILY_MODEL_FEATURES) + ["doy_sin", "doy_cos", "month_sin", "month_cos"] + list(STATIC_COLS)
