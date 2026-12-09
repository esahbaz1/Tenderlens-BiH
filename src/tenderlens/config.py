"""Podrazumijevane vrijednosti pipeline-a; nadjačavaju se s config/pipeline.yaml i CLI argumentima."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "paths": {"data_dir": "data/clean", "out_dir": "data/features"},
    "thresholds": {
        "extreme_value": 1.0e10,
        "extreme_estimate": 1.0e10,
        "extreme_offers": 1000,
        "placeholder_value": 1.0,
        "ratio_min": 0.01,
        "ratio_max": 100.0,
        "near_cap_low": 0.9,
        "cap_quantile": 0.995,
        "cap_value_min": 1.0,
        "cap_value_max": 1.0e7,
        "days_clip_low": -60,
        "days_clip_high": 365,
    },
    "text": {"model": "classla/bcms-bertic", "max_len": 64, "chunk": 50_000, "batch": 256},
    "baselines": {
        "eval_sample": 200_000,
        "train_sample": 30_000,
        "lof_sample": 50_000,
        "lof_neighbors": 35,
        "seed": 42,
    },
}


def _merge(base: dict, extra: dict | None) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """DEFAULTS <- yaml (ako postoji) <- overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if path and Path(path).exists():
        with open(path, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    return _merge(cfg, overrides)
