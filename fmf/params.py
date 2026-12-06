"""Load YAML configuration and compute derived physical quantities.

All quantities are SI. Angles in rad unless the name ends with _deg.
Per-channel quantities are numpy arrays of length n_ch.
"""
from __future__ import annotations

import copy
import math
import pathlib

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
    """Torque on the nut for an axial load F (>= 0) on a trapezoidal lead screw.

    Returns (T_raise, T_lower):
      T_raise: torque needed to move the nut against the load (> 0).
      T_lower: torque needed to move the nut with the load. Negative means the
               load back-drives the screw.
    """
    tan_l = lead / (math.pi * d_mean)
    mu_p = mu / math.cos(half_angle)
    r = d_mean / 2
    T_raise = F * r * (tan_l + mu_p) / (1 - mu_p * tan_l)
    T_lower = F * r * (mu_p - tan_l) / (1 + mu_p * tan_l)
    return T_raise, T_lower


def slip_time(theta: float, alpha: float, Omega: float) -> tuple[float, float]:
    """Time and arrival speed to slip `theta` from rest under acceleration alpha,
    relative speed capped at Omega (the sleeve cannot turn backward in the world)."""
    t_free = math.sqrt(2 * theta / alpha)
    if alpha * t_free <= Omega:
        return t_free, alpha * t_free
    t1 = Omega / alpha
    return t1 + (theta - 0.5 * alpha * t1**2) / Omega, Omega


def min_shaft_speed(theta: float, alpha: float, t_avail: float) -> float:
    """Smallest Omega with slip_time(theta, alpha, Omega) <= t_avail (inf if impossible)."""
    disc = t_avail**2 - 2 * theta / alpha
    if disc < 0:
        return math.inf
    return alpha * (t_avail - math.sqrt(disc))


class Derived:
    def __init__(self, cfg: dict, lead: float | None = None, retune: bool | None = None):
        self.cfg = c = cfg
        p, rs, e, fg_c, ct = c["parts"], c["resonator"], c["escapement"], c["finger"], c["control"]
        m, g = p["motor"], p["gear"]

        # ---- motor / supply
        self.N = g["ratio"]
        self.eta_gear = g["efficiency"]
        self.R, self.Kt, self.Ke, self.L = m["R"], m["Kt"], m["Ke"], m["L"]
        self.I0 = m.get("I_noload", 0.0)
        self.V_max, self.V_min = p["supply"]["V_max"], p["supply"]["V_min"]

        # ---- lead screw
        ls = p["lead_screw"]
        self.lead = lead if lead is not None else ls["lead"]
        self.d_mean = ls["d_mean"]
        self.half_angle = math.radians(ls["thread_half_angle_deg"])
        self.mu_screw = ls["mu"]

        # ---- finger
        self.joint_names = fg_c["joints"]
        self.lengths = np.array(fg_c["lengths"])
        self.masses = np.array(fg_c["masses"])
        self.com_ratio = np.array(fg_c["com_ratio"])
        self.q_range = np.radians(np.array(fg_c["range_deg"], dtype=float))
        self.r_pulley = fg_c["pulley_radius"]
        self.r_pass = fg_c["pass_radius"]
        self.F_tip = fg_c["fingertip_force"]
        nj = len(self.lengths)
        self.n_joints = nj
        Rm = np.zeros((nj, nj))  # Rm[j, i]: moment arm of tendon j at joint i
        for j in range(nj):
            for i in range(j + 1):
                Rm[j, i] = self.r_pulley if i == j else self.r_pass
        self.Rm = Rm

        # ---- channels -> joints
        n = rs["n_channels"]
        self.n_ch = n
        cmap = rs.get("channel_map") or [[k // 2, "close" if k % 2 == 0 else "open"] for k in range(n)]
        cmap = cmap[:n]
        self.ch_joint = np.array([int(x[0]) for x in cmap])
        self.ch_dir = np.array([1 if x[1] == "close" else -1 for x in cmap])
        self.joint_A = np.full(nj, -1); self.joint_B = np.full(nj, -1)
        for k in range(n):
            (self.joint_A if self.ch_dir[k] > 0 else self.joint_B)[self.ch_joint[k]] = k
        self.f_target = rs["f0"] * rs["ratio"] ** np.arange(n)
        self.zeta = rs["zeta"]
        self.amp_target = math.radians(rs["target_amp_deg"])
        self.amp_max = math.radians(rs.get("max_amp_deg", 90.0))
        self.th = math.radians(rs["threshold_deg"])
        self.spring_radius = rs["spring_radius"]

        # ---- escapement / drag / differential
        self.Z = e["teeth"]
        self.beat = math.pi / self.Z          # half tooth [rad of sleeve]
        self.R_e = e["wheel_radius"]
        self.lock_depth = e["lock_depth"]
        self.mu_pallet = e["mu_pallet"]
        self.draw = math.radians(e["draw_deg"])
        self.zone = math.radians(e["unlock_zone_deg"])
        self.g_diff = e["diff_gain"]
        self.J_sleeve = e["J_sleeve"]
        self.J_nut = e["J_nut"]
        self.J_eff = self.J_sleeve + self.g_diff**2 * self.J_nut
        self.drag_margin = e["drag_margin"]
        self.face_error = math.radians(e.get("face_error_deg", 0.0))
        self.E_imp_fixed = e.get("E_impulse")

        if e["design_tension"] == "auto":
            from . import finger as fgm
            worst = np.zeros(nj)
            grid = [np.linspace(lo, hi, 7) for lo, hi in self.q_range]
            for q in np.array(np.meshgrid(*grid)).reshape(nj, -1).T:
                worst = np.maximum(worst, np.abs(fgm.tendon_tensions(self, q, self.F_tip)))
            rnd = e.get("design_tension_round", 0.5)
            self.F_design = np.ceil(worst / rnd) * rnd
        else:
            self.F_design = np.broadcast_to(np.asarray(e["design_tension"], float), (nj,)).copy()
        self.T_raise_design = np.array([self.screw(F)[0] for F in self.F_design])
        self.T_drag_joint = self.drag_margin * self.g_diff * self.T_raise_design
        self.T_drag = self.T_drag_joint[self.ch_joint]                     # per channel
        self.E_unlock_noload = np.array([self.unlock_work(T) for T in self.T_drag])
        self.E_unlock_worst = np.array([self.unlock_work(T + self.g_diff * Tr) for T, Tr
                                        in zip(self.T_drag, self.T_raise_design[self.ch_joint])])

        # ---- ring inertia per channel (wall-ratio rule)
        w = 2 * np.pi * self.f_target
        J_need = self.E_unlock_worst / self.zone / (rs["wall_ratio_max"] * w**2 * self.th)
        rnd = rs.get("J_ring_round", 0.0)
        if rnd:
            J_need = np.ceil(J_need / rnd) * rnd
        self.J_r = np.maximum(rs["J_ring"], J_need)

        # ---- shaft inertia (everything rigidly turning with the shaft, rings excluded)
        sh = p["shaft"]
        r_sh = sh["diameter"] / 2
        m_rod = sh["density"] * math.pi * r_sh**2 * sh["length"]
        self.J_motor_ref = self.N**2 * m["J_rotor"]
        self.J_flywheel = p.get("flywheel", {}).get("J", 0.0)
        self.J_hubs = n * p["hub"]["J"]
        self.J_shaft = (
            self.J_motor_ref + g["J_out"] + 0.5 * m_rod * r_sh**2 + self.J_hubs
            + n * self.J_sleeve + nj * self.J_nut + self.J_flywheel
        )
        self.T_bearing = sh["bearing_torque"]

        # ---- shaft speed
        self.speed_margin = ct.get("speed_margin", 1.5)
        self.Omega_min = self.shaft_speed_lower_bound()
        bs = ct["base_speed_rpm"]
        self.Omega = self.speed_margin * self.Omega_min if bs == "auto" else bs * 2 * math.pi / 60
        self.ramp = ct["ramp_time"]

        # ---- springs: start from the uncoupled values, retune so coupled peaks hit f_target
        self.K = self.J_r * w**2
        self._update_damping()
        do_retune = rs.get("retune_springs", False) if retune is None else retune
        if do_retune:
            self.retune_springs()
        self.K_nominal = self.K.copy()
        err = rs.get("spring_error")
        if err is not None:
            self.K = self.K * np.asarray(err, float)   # as-built springs; damping keeps the nominal C

        # ---- drive table
        tbl = ct.get("drive_freqs")
        self.drive_freqs = np.asarray(tbl, float) if tbl is not None else self.f_target.copy()

    # ----------------------------------------------------------------- helpers
    @property
    def f(self):
        """Uncoupled natural frequency of each ring with its (as-built) spring."""
        return np.sqrt(self.K / self.J_r) / (2 * np.pi)

    def _update_damping(self):
        self.C = 2 * self.zeta * np.sqrt(self.K * self.J_r)

    def retune_springs(self, iters: int = 30, tol: float = 1e-5):
        from . import linear
        for _ in range(iters):
            C_eq = linear.escapement_damping(self, self.E_unlock_noload)
            pk = linear.ring_peaks(self, C=C_eq, fine=True)
            ratio = self.f_target / pk
            self.K = self.K * ratio**2
            self._update_damping()
            if np.max(np.abs(ratio - 1)) < tol:
                break

    def screw(self, F: float):
        return screw_torques(F, self.lead, self.d_mean, self.half_angle, self.mu_screw)

    @property
    def joint_per_tooth(self) -> float:
        """Joint angle per escape-wheel tooth [rad], other joints fixed."""
        return self.g_diff * self.lead / (self.Z * self.r_pulley)

    def unlock_split(self, T_pallet: float) -> tuple[float, float]:
        """(friction part, draw part) of the unlock work [J]."""
        Ft = T_pallet / self.R_e
        mu, td = self.mu_pallet, math.tan(self.draw)
        k = Ft * self.lock_depth / (1 - mu * td)
        return k * mu, k * td

    def unlock_work(self, T_pallet: float) -> float:
        return sum(self.unlock_split(T_pallet))

    def leak_fraction(self, k: int) -> float:
        """Fraction of the drop energy that reaches ring k if the drop happens while
        the ring pin touches the lever (see escapement.yaml)."""
        m_wheel = self.J_eff / self.R_e**2
        r_eff = self.lock_depth / self.zone
        m_lever = self.J_r[k] / r_eff**2
        return m_wheel / m_lever * math.sin(self.face_error) ** 2

    def alpha_design(self) -> np.ndarray:
        """Sleeve acceleration when moving against the design tension, per channel."""
        return (self.T_drag - self.g_diff * self.T_raise_design[self.ch_joint]) / self.J_eff

    def shaft_speed_lower_bound(self) -> float:
        """Lowest shaft speed at which every channel's sleeve can slip one beat
        within half a ring period against the design tension (no-load if that is
        impossible for some channel)."""
        a_d = self.alpha_design()
        a_0 = self.T_drag / self.J_eff
        om, feasible = [], []
        for k in range(self.n_ch):
            t = 1 / (2 * self.f_target[k])
            v = min_shaft_speed(self.beat, a_d[k], t)
            feasible.append(math.isfinite(v))
            if not math.isfinite(v):
                v = min_shaft_speed(self.beat, a_0[k], t)
            om.append(v)
        self.Omega_min_per_ch = np.array(om)
        self.Omega_min_feasible_at_design = np.array(feasible)
        return float(np.max(om))

    def shaft_load_torque(self) -> float:
        """Mean shaft load: all sleeves dragging + bearings [N·m]."""
        return float(self.T_drag.sum()) + self.T_bearing

    def base_voltage(self, Omega: float | None = None) -> tuple[float, float]:
        """Steady voltage and current to hold the shaft at Omega."""
        Om = self.Omega if Omega is None else Omega
        I = self.shaft_load_torque() / (self.N * self.Kt * self.eta_gear) + self.I0
        V = I * self.R + self.Ke * self.N * Om
        return V, I
