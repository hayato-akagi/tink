"""Load YAML configuration and compute derived physical quantities.

All quantities are SI. Angles in rad unless the name ends with _deg.
"""
from __future__ import annotations

import copy
import math
import pathlib
from dataclasses import dataclass, field

import numpy as np
import yaml

CONFIG_DIR = pathlib.Path(__file__).resolve().parent.parent / "config"
CONFIG_FILES = ["parts", "resonator", "escapement", "finger", "control", "sim"]


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(config_dir: pathlib.Path | str = CONFIG_DIR, overrides: dict | None = None) -> dict:
    config_dir = pathlib.Path(config_dir)
    cfg = {}
    for name in CONFIG_FILES:
        with open(config_dir / f"{name}.yaml") as f:
            cfg[name] = yaml.safe_load(f)
    if overrides:
        cfg = _deep_update(copy.deepcopy(cfg), overrides)
    return cfg


def screw_torques(F: float, lead: float, d_mean: float, half_angle: float, mu: float):
    """Torque on the nut for an axial load F on a trapezoidal lead screw.

    Returns (T_raise, T_lower):
      T_raise: torque needed to move the nut against the load (> 0).
      T_lower: torque needed to move the nut with the load. Negative means the
               load back-drives the screw, and -T_lower is the torque needed to
               hold it while it moves slowly.
    """
    tan_l = lead / (math.pi * d_mean)
    mu_p = mu / math.cos(half_angle)
    r = d_mean / 2
    T_raise = F * r * (tan_l + mu_p) / (1 - mu_p * tan_l)
    T_lower = F * r * (mu_p - tan_l) / (1 + mu_p * tan_l)
    return T_raise, T_lower


@dataclass
class Derived:
    cfg: dict
    lead: float | None = None  # override lead screw lead
    # filled in __post_init__
    d: dict = field(default_factory=dict)

    def __post_init__(self):
        c = self.cfg
        p, rs, e, fg = c["parts"], c["resonator"], c["escapement"], c["finger"]
        m, g = p["motor"], p["gear"]

        self.N = g["ratio"]
        self.eta_gear = g["efficiency"]
        self.R, self.Kt, self.Ke, self.L = m["R"], m["Kt"], m["Ke"], m["L"]
        self.I0 = m.get("I_noload", 0.0)
        self.V_max, self.V_min = p["supply"]["V_max"], p["supply"]["V_min"]

        # ---- resonators
        n = rs["n_channels"]
        self.n_ch = n
        self.f = rs["f0"] * rs["ratio"] ** np.arange(n)
        self.J_r = rs["J_ring"]
        self.zeta = rs["zeta"]
        self.K = self.J_r * (2 * np.pi * self.f) ** 2
        self.C = 2 * self.zeta * np.sqrt(self.K * self.J_r)
        self.amp_target = math.radians(rs["target_amp_deg"])
        self.th = math.radians(rs["threshold_deg"])
        self.spring_radius = rs["spring_radius"]
        self.n_joints = n // 2

        # ---- shaft inertia (everything rigidly turning with the shaft, rings excluded)
        sh = p["shaft"]
        r_sh = sh["diameter"] / 2
        m_rod = sh["density"] * math.pi * r_sh**2 * sh["length"]
        J_rod = 0.5 * m_rod * r_sh**2
        self.J_motor_ref = self.N**2 * m["J_rotor"]
        self.J_sleeve = e["J_sleeve"]
        self.J_nut = e["J_nut"]
        self.J_shaft = (
            self.J_motor_ref + g["J_out"] + J_rod + n * p["hub"]["J"]
            + n * self.J_sleeve + self.n_joints * self.J_nut
            + p.get("flywheel", {}).get("J", 0.0)
        )
        self.T_bearing = sh["bearing_torque"]

        # ---- lead screw
        ls = p["lead_screw"]
        self.lead = self.lead if self.lead is not None else ls["lead"]
        self.d_mean = ls["d_mean"]
        self.half_angle = math.radians(ls["thread_half_angle_deg"])
        self.mu_screw = ls["mu"]

        # ---- escapement / drag / differential
        self.Z = e["teeth"]
        self.beat = math.pi / self.Z          # half tooth [rad of sleeve]
        self.R_e = e["wheel_radius"]
        self.lock_depth = e["lock_depth"]
        self.mu_pallet = e["mu_pallet"]
        self.draw = math.radians(e["draw_deg"])
        self.F_design = e["design_tension"]
        self.g_diff = e["diff_gain"]
        self.E_imp = e["E_impulse"]
        self.zone = math.radians(e["unlock_zone_deg"])
        Tr, Tl = self.screw(self.F_design)
        self.T_drag = e["drag_margin"] * self.g_diff * Tr

        # ---- finger
        self.lengths = np.array(fg["lengths"])
        self.masses = np.array(fg["masses"])
        self.com_ratio = np.array(fg["com_ratio"])
        self.q_range = np.radians(np.array(fg["range_deg"], dtype=float))
        self.r_pulley = fg["pulley_radius"]
        self.r_pass = fg["pass_radius"]
        self.F_tip = fg["fingertip_force"]
        nj = self.n_joints
        Rm = np.zeros((nj, nj))  # Rm[j, i]: moment arm of tendon j at joint i
        for j in range(nj):
            for i in range(j + 1):
                Rm[j, i] = self.r_pulley if i == j else self.r_pass
        self.Rm = Rm

        # ---- control
        ct = c["control"]
        self.Omega = ct["base_speed_rpm"] * 2 * math.pi / 60
        self.ramp = ct["ramp_time"]

    # ----------------------------------------------------------------- helpers
    def screw(self, F: float):
        return screw_torques(F, self.lead, self.d_mean, self.half_angle, self.mu_screw)

    @property
    def joint_per_tooth(self) -> float:
        """Joint angle per escape-wheel tooth [rad], other joints fixed."""
        return self.g_diff * self.lead / (self.Z * self.r_pulley)

    def unlock_work(self, T_pallet: float) -> float:
        """Work to slide the pallet out of the lock against draw and friction [J]."""
        Ft = T_pallet / self.R_e
        mu, td = self.mu_pallet, math.tan(self.draw)
        return Ft * self.lock_depth * (mu + td) / (1 - mu * td)

    def unlock_split(self, T_pallet: float) -> tuple[float, float]:
        """(friction part, draw part) of the unlock work [J]. Draw is conservative."""
        Ft = T_pallet / self.R_e
        mu, td = self.mu_pallet, math.tan(self.draw)
        k = Ft * self.lock_depth / (1 - mu * td)
        return k * mu, k * td

    def shaft_load_torque(self) -> float:
        """Mean shaft load: all sleeves dragging + bearings [N·m]."""
        return self.n_ch * self.T_drag + self.T_bearing

    def base_voltage(self, Omega: float | None = None) -> tuple[float, float]:
        """Steady voltage and current to hold the shaft at Omega."""
        Om = self.Omega if Omega is None else Omega
        I = self.shaft_load_torque() / (self.N * self.Kt * self.eta_gear) + self.I0
        V = I * self.R + self.Ke * self.N * Om
        return V, I
