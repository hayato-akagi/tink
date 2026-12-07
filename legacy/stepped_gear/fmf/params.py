"""Load the YAML configuration (all config/*.yaml files, one dict per file).

Units are SI unless the key ends with _deg, _mm, _rpm, _s, _jpy (as named).
"""
from __future__ import annotations

import copy
import math
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
RESULTS_DIR = ROOT / "results"


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(config_dir: pathlib.Path | str = CONFIG_DIR, overrides: dict | None = None) -> dict:
    """Every config/<name>.yaml becomes cfg[<name>]. `overrides` is deep-merged on top."""
    config_dir = pathlib.Path(config_dir)
    cfg = {}
    for path in sorted(config_dir.glob("*.yaml")):
        with open(path) as f:
            cfg[path.stem] = yaml.safe_load(f)
    if overrides:
        cfg = _deep_update(copy.deepcopy(cfg), overrides)
    return cfg


def rpm(x: float) -> float:
    """rev/min -> rad/s"""
    return x * 2 * math.pi / 60


def screw_torques(F: float, lead: float, d_mean: float, half_angle: float, mu: float):
    """Torque on a trapezoidal lead screw for an axial load F >= 0.

    Returns (T_raise, T_lower): T_raise drives against the load (> 0).
    T_lower < 0 means the load back-drives the screw (not self-locking).
    """
    tan_l = lead / (math.pi * d_mean)
    mu_p = mu / math.cos(half_angle)
    r = d_mean / 2
    T_raise = F * r * (tan_l + mu_p) / (1 - mu_p * tan_l)
    T_lower = F * r * (mu_p - tan_l) / (1 + mu_p * tan_l)
    return T_raise, T_lower


def screw_efficiency(lead: float, d_mean: float, half_angle: float, mu: float) -> float:
    """Forward efficiency F*lead / (2*pi*T_raise)."""
    T, _ = screw_torques(1.0, lead, d_mean, half_angle, mu)
    return lead / (2 * math.pi * T)
