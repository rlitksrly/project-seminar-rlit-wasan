"""Solar geometry, PV output model (with cell-temperature derating), clearness index."""
from __future__ import annotations

import numpy as np


def solar_geometry(doy, hour, minute, lat_deg, lon_deg, cfg: dict):
    """Vectorised solar geometry for a (T, N) block.

    doy, hour, minute : 1-D arrays of length T (local Asia/Bangkok wall clock)
    lat_deg, lon_deg  : 1-D arrays of length N (districts)

    Returns (float32, shape (T, N)): cos_zenith, ghi_ext (W/m2 TOA), cos_incidence
    on a south-facing plane tilted at the district latitude.
    """
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))[None, :]
    lon = np.asarray(lon_deg, dtype=np.float64)[None, :]
    tz_h = float(cfg["project"]["timezone_offset_hours"])
    doy = np.asarray(doy, dtype=np.float64)[:, None]
    hour = np.asarray(hour, dtype=np.float64)[:, None]
    minute = np.asarray(minute, dtype=np.float64)[:, None]

    gamma = 2.0 * np.pi / 365.0 * (doy - 1.0 + (hour + minute / 60.0 - 12.0) / 24.0)
    eot = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )
    solar_time_min = hour * 60.0 + minute + eot + 4.0 * lon - 60.0 * tz_h
    omega = np.radians((solar_time_min / 60.0 - 12.0) * 15.0)
    cos_zen = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(omega)
    cos_zen = np.clip(cos_zen, -1.0, 1.0)

    e0 = (
        1.00011
        + 0.034221 * np.cos(gamma)
        + 0.00128 * np.sin(gamma)
        + 0.000719 * np.cos(2.0 * gamma)
        + 0.000077 * np.sin(2.0 * gamma)
    )
    s0 = float(cfg["solar"]["solar_constant"])
    g_ext = s0 * e0 * np.maximum(cos_zen, 0.0)

    # Incidence angle on a south-facing surface (azimuth 0 = south, beta = latitude).
    tilt_setting = str(cfg["solar"]["pv_tilt"]).lower()
    if tilt_setting == "latitude":
        beta_deg = np.asarray(lat_deg, dtype=np.float64)
    else:
        beta_deg = np.full(np.asarray(lat_deg).shape, float(cfg["solar"]["pv_tilt"]))
    beta = np.radians(beta_deg)[None, :]
    cos_inc = np.sin(decl) * np.sin(lat - beta) + np.cos(decl) * np.cos(lat - beta) * np.cos(omega)
    cos_inc = np.clip(cos_inc, 0.0, 1.0)

    return (
        cos_zen.astype(np.float32),
        g_ext.astype(np.float32),
        cos_inc.astype(np.float32),
    )


def pv_features(ghi, dni, dhi, temp, cos_inc, lat_deg, cfg: dict):
    """Plane-of-array irradiance, cell temperature and normalised PV output (kW/kWp)."""
    beta = np.radians(np.asarray(lat_deg, dtype=np.float64))[None, :].astype(np.float32)
    albedo = np.float32(cfg["solar"]["ground_albedo"])
    noct = np.float32(cfg["solar"]["noct_c"])
    gamma_t = np.float32(cfg["solar"]["temp_coeff_per_c"])

    ghi = np.asarray(ghi, dtype=np.float32)
    dni = np.asarray(dni, dtype=np.float32)
    dhi = np.asarray(dhi, dtype=np.float32)
    temp = np.asarray(temp, dtype=np.float32)
    cos_inc = np.asarray(cos_inc, dtype=np.float32)

    poa = (
        dni * cos_inc
        + dhi * (1.0 + np.cos(beta)) / 2.0
        + ghi * albedo * (1.0 - np.cos(beta)) / 2.0
    )
    poa = np.maximum(poa, 0.0)
    t_cell = temp + ((noct - 20.0) / 800.0) * poa
    p_pv = (poa / 1000.0) * (1.0 + gamma_t * (t_cell - 25.0))
    p_pv = np.maximum(p_pv, 0.0)
    return poa.astype(np.float32), t_cell.astype(np.float32), p_pv.astype(np.float32)


def clearness_hourly(ghi, g_ext, min_ext: float = 20.0):
    """Hourly clearness index Kt = GHI / TOA-GHI; 0 at night, plus is_day flag."""
    ghi = np.asarray(ghi, dtype=np.float32)
    g_ext = np.asarray(g_ext, dtype=np.float32)
    is_day = g_ext >= np.float32(min_ext)
    kt = np.where(is_day, np.clip(ghi / np.maximum(g_ext, 1.0), 0.0, 1.5), 0.0)
    return kt.astype(np.float32), is_day.astype(np.float32)
