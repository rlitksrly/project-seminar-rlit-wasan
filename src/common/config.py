"""Configuration, path helpers, season/split lookups for the offline pipeline."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "pipeline.yaml"

SEASON_ORDER = ["cool", "hot", "rainy"]
SPLIT_ORDER = ["train", "val", "test"]


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if not p.is_absolute():
        p = ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    cfg["_config_path"] = str(p)
    return cfg


def resolve_path(cfg: dict, rel: str | Path) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def output_path(cfg: dict, key: str) -> Path:
    return resolve_path(cfg, cfg["outputs"][key])


def input_path(cfg: dict, key: str) -> Path:
    return resolve_path(cfg, cfg["paths"][key])


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int | None = None) -> None:
    s = int(seed if seed is not None else load_config()["project"]["seed"])
    random.seed(s)
    np.random.seed(s)


def active_split(cfg: dict) -> dict:
    mode = cfg["split"]["mode"]
    return cfg["split"][mode]


def split_label_for_year(cfg: dict, year: int) -> str:
    block = active_split(cfg)
    for name in SPLIT_ORDER:
        lo, hi = block[f"{name}_years"]
        if lo <= year <= hi:
            return name
    raise ValueError(f"Target year {year} is not covered by split config {block}")


def season_lookup(cfg: dict) -> np.ndarray:
    """Length-13 object array mapping month 1..12 -> season name."""
    arr = np.full(13, None, dtype=object)
    for name in SEASON_ORDER:
        for m in cfg["features"]["seasons"][name]:
            arr[int(m)] = name
    if any(arr[m] is None for m in range(1, 13)):
        raise ValueError("Season config does not cover months 1..12")
    return arr


def season_id_lookup(cfg: dict) -> np.ndarray:
    """Length-13 int8 array mapping month 1..12 -> season id (cool=0, hot=1, rainy=2)."""
    names = season_lookup(cfg)
    out = np.zeros(13, dtype=np.int8)
    for m in range(1, 13):
        out[m] = SEASON_ORDER.index(names[m])
    return out


def kernel_geo_info(province: str, district: str) -> str:
    return f"{province.strip()}|{district.strip()}"
