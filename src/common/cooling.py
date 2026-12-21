"""Heat Index (NOAA/Rothfusz) and Cooling Degree Hours (CDH)."""
from __future__ import annotations

import numpy as np


def heat_index_c(temp_c, rh_pct):
    """NOAA heat index in degC from air temperature (degC) and RH (%)."""
    t = np.asarray(temp_c, dtype=np.float32)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float32), 0.0, 100.0)
    tf = t * 1.8 + 32.0

    hi = (
        -42.379
        + 2.04901523 * tf
        + 10.14333127 * rh
        - 0.22475541 * tf * rh
        - 6.83783e-3 * tf ** 2
        - 5.481717e-2 * rh ** 2
        + 1.22874e-3 * tf ** 2 * rh
        + 8.5282e-4 * tf * rh ** 2
        - 1.99e-6 * tf ** 2 * rh ** 2
    )
    dry_adj = np.where(
        (rh < 13.0) & (tf >= 80.0) & (tf <= 112.0),
        ((13.0 - rh) / 4.0) * np.sqrt(np.maximum(0.0, (17.0 - np.abs(tf - 95.0)) / 17.0)),
        0.0,
    )
    humid_adj = np.where(
        (rh > 85.0) & (tf >= 80.0) & (tf <= 87.0),
        ((rh - 85.0) / 10.0) * ((87.0 - tf) / 5.0),
        0.0,
    )
    hi = hi - dry_adj + humid_adj

    simple = 0.5 * (tf + 61.0 + (tf - 68.0) * 1.2 + rh * 0.094)
    hi_f = np.where(tf < 80.0, simple, hi)
    hi_c = (hi_f - 32.0) / 1.8
    hi_c = np.maximum(hi_c, t)  # perceived temperature cannot be below air temperature
    return hi_c.astype(np.float32)


def cdh_hour(temp_c, base_c: float):
    """Hourly cooling degree hours: max(T - base, 0), degC*h."""
    t = np.asarray(temp_c, dtype=np.float32)
    return np.maximum(t - np.float32(base_c), 0.0).astype(np.float32)
