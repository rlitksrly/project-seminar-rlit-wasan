"""FAO-56 hourly Penman-Monteith reference evapotranspiration (ET0)."""
from __future__ import annotations

import numpy as np


def et0_hourly(temp_c, rh_pct, wind_kmh, ghi, g_ext, cos_zen, cloud_pct, elevation_m, cfg: dict):
    """Hourly ET0 (mm/h) following FAO-56 Chapter 3 (Eq. 53) with hourly Rn.

    Inputs are (T, N) float arrays; elevation_m is (N,).
    cloud_pct is used only for the nocturnal longwave cloudiness ratio.
    Returns (et0_mm_h, vpd_kpa).
    """
    temp = np.asarray(temp_c, dtype=np.float32)
    rh = np.asarray(rh_pct, dtype=np.float32)
    wind = np.asarray(wind_kmh, dtype=np.float32)
    ghi = np.asarray(ghi, dtype=np.float32)
    g_ext = np.asarray(g_ext, dtype=np.float32)
    cloud = np.asarray(cloud_pct, dtype=np.float32)
    z = np.asarray(elevation_m, dtype=np.float32)[None, :]

    albedo = np.float32(cfg["agriculture"]["et0_albedo"])

    # Vapour pressure (kPa)
    es = 0.6108 * np.exp(17.27 * temp / (temp + 237.3))
    ea = es * np.clip(rh, 0.0, 100.0) / 100.0
    vpd = np.maximum(es - ea, 0.0)

    # Radiation in MJ m-2 h-1 (1 W/m2 = 0.0036 MJ m-2 h-1)
    rs = ghi * np.float32(0.0036)
    ra = g_ext * np.float32(0.0036)
    rso = (0.75 + 2e-5 * z) * ra

    sun_up = cos_zen > 0.0
    cloud_frac = np.clip(cloud / 100.0, 0.0, 1.0)
    ratio_day = np.clip(rs / np.maximum(rso, 1e-4), 0.25, 1.0)
    ratio_night = 1.0 - 0.75 * cloud_frac  # cloudiness proxy when Rs = 0 at night
    ratio = np.where(sun_up & (rso > 1e-4), ratio_day, ratio_night)
    ratio = np.clip(ratio, 0.25, 1.0)

    t_k = temp + 273.15
    sigma = np.float32(2.043e-10)  # MJ K-4 m-2 h-1 (FAO-56 hourly)
    rnl = sigma * (t_k ** 4) * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0))) * (1.35 * ratio - 0.35)
    rnl = np.maximum(rnl, 0.0)
    rns = (1.0 - albedo) * rs
    rn = rns - rnl
    g_soil = np.where(sun_up, 0.1 * rn, 0.5 * rn)

    delta = 4098.0 * es / ((temp + 237.3) ** 2)
    pressure = 101.3 * (((293.0 - 0.0065 * z) / 293.0) ** 5.26)
    gamma = 0.000665 * pressure
    u2 = 0.748 * (wind / 3.6)  # 10 m wind (km/h) -> 2 m wind (m/s)

    numerator = 0.408 * delta * (rn - g_soil) + gamma * (37.0 / (temp + 273.0)) * u2 * vpd
    denominator = delta + gamma * (1.0 + 0.34 * u2)
    et0 = np.maximum(numerator / denominator, 0.0)
    return et0.astype(np.float32), vpd.astype(np.float32)
