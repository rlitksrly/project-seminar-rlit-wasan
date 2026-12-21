"""Spatial neighbours: Haversine distance matrix and IDW neighbour weights."""
from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat_deg, lon_deg) -> np.ndarray:
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_neighbor_weights(lat_deg, lon_deg, k: int = 5, max_dist_km: float = 100.0, power: float = 1.0):
    """Row-normalised IDW weights W (N, N); W[i, j] = weight of neighbour j for district i.

    Neighbours are the k nearest districts within max_dist_km (self excluded).
    If fewer than k districts are inside the radius, the k nearest are used.
    Diagonal is exactly zero (no self-influence).
    """
    d = haversine_km(lat_deg, lon_deg)
    np.fill_diagonal(d, np.inf)
    n = d.shape[0]
    W = np.zeros((n, n), dtype=np.float64)
    n_within = np.zeros(n, dtype=np.int32)
    for i in range(n):
        order = np.argsort(d[i], kind="mergesort")
        within = [j for j in order[:k] if d[i, j] <= max_dist_km]
        n_within[i] = len(within)
        chosen = within if len(within) >= k else list(order[:k])
        dd = d[i, chosen]
        w = 1.0 / np.power(dd, float(power))
        w = w / w.sum()
        W[i, chosen] = w
    return W, n_within
