"""Brushed DC motor with a reduction to the common shaft.

Electrical (L = 0):   V = R i + Ke w_m
Mechanical (motor):   J_eq dw_m/dt = Kt (i - I0) - T_load / (N eta)      (moving in +w)
R, Kt, Ke are derived from the datasheet points (no load and stall), which
reproduces the datasheet max-efficiency point (checked in tests).

In MuJoCo the same law is the 'general' actuator (spec 6.1): with ctrl = V,
torque at the shaft = eta N Kt / R * V - eta N^2 Kt Ke / R * w_shaft
(gainprm = eta N Kt/R, biasprm = [0, 0, -eta N^2 Kt Ke/R]). The inductance
version (current integrated outside MuJoCo) is kept as an option.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .params import rpm


@dataclass
class DCMotor:
    R: float
    Kt: float
    Ke: float
    I0: float
    J: float
    L: float
    I_cont: float
    thermal_C: float
    dT_allow: float
    V_nom: float
    name: str = ""

    @classmethod
    def from_config(cls, m: dict) -> "DCMotor":
        V = m["V_nominal"]
        R = V / m["stall_current"]
        Kt = m["stall_torque"] / (m["stall_current"] - m["I_noload"])
        Ke = (V - m["I_noload"] * R) / rpm(m["no_load_rpm"])
        return cls(R=R, Kt=Kt, Ke=Ke, I0=m["I_noload"], J=m["J_rotor"], L=m.get("L", 0.0),
                   I_cont=m["I_cont"], thermal_C=m["thermal_C"], dT_allow=m["dT_allow"], V_nom=V,
                   name=m.get("model", ""))

    # ---- steady state
    def steady(self, T_m: float, w_m: float):
        """Current and voltage to give shaft torque T_m (motor side) at speed w_m."""
        i = T_m / self.Kt + self.I0
        return i, i * self.R + self.Ke * w_m

    @property
    def P_cont(self) -> float:
        return self.I_cont**2 * self.R

    @property
    def R_th(self) -> float:
        """Thermal resistance chosen so that I_cont gives exactly dT_allow."""
        return self.dT_allow / self.P_cont

    def burst_time(self, I_rms: float) -> float:
        """Time from ambient until dT_allow at copper loss I_rms^2 R (first-order model)."""
        P = I_rms**2 * self.R
        if P * self.R_th <= self.dT_allow:
            return math.inf
        tau = self.R_th * self.thermal_C
        return -tau * math.log(1 - self.dT_allow / (P * self.R_th))


@dataclass
class Move:
    t: float          # duration [s]
    i_rms: float      # RMS motor current over the move [A]
    i_peak: float
    w_peak: float     # peak shaft speed [rad/s]
    ok: bool


def rest_to_rest(mot: DCMotor, N: float, eta: float, J_shaft: float, T_load_shaft: float,
                 theta_shaft: float, V: float, I_lim: float, w_cap: float, dt: float = 1e-4) -> Move:
    """Time-optimal rest-to-rest move of the common shaft by theta_shaft under
    |V| <= V, |i| <= I_lim, w_shaft <= w_cap: full drive, then full braking
    (bang-bang), switching found by bisection. The load opposes the motion."""
    J_eq = mot.J + J_shaft / N**2
    T_L = T_load_shaft / (N * eta) + mot.Kt * mot.I0      # friction-like, at the motor
    w_cap_m = w_cap * N
    target = theta_shaft * N
    i_hold = T_L / mot.Kt

    if (min(I_lim, V / mot.R) * mot.Kt) <= T_L:
        return Move(math.inf, math.nan, math.nan, 0.0, False)

    def simulate(theta_switch, record=False):
        w = th = t = 0.0
        isq = 0.0; ipk = 0.0; wpk = 0.0
        phase = 0
        while True:
            if phase == 0:
                if th >= theta_switch:
                    phase = 1
                    continue
                i = min(I_lim, (V - mot.Ke * w) / mot.R)
                if w >= w_cap_m:
                    i = min(i, i_hold)
            else:
                i = max(-I_lim, (-V - mot.Ke * w) / mot.R)
            acc = (mot.Kt * i - T_L) / J_eq
            w_new = w + acc * dt
            if phase == 0 and w_new > w_cap_m:
                w_new = w_cap_m
            if phase == 1 and w_new <= 0:
                frac = w / (w - w_new) if w > w_new else 0.0
                th += 0.5 * w * dt * frac
                t += dt * frac
                isq += i * i * dt * frac
                break
            th += 0.5 * (w + w_new) * dt
            w = w_new
            t += dt
            isq += i * i * dt
            ipk = max(ipk, abs(i)); wpk = max(wpk, w)
            if t > 10:
                return th, t, math.nan, ipk, wpk
        return th, t, math.sqrt(isq / t), ipk, wpk

    lo, hi = 0.0, target
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        th, *_ = simulate(mid)
        if th < target:
            lo = mid
        else:
            hi = mid
    th, t, irms, ipk, wpk = simulate(lo)
    # the bisection lands within one time step of the target; 1 % in angle is < 0.5 % in time
    return Move(t, irms, ipk, wpk / N, abs(th - target) <= 0.01 * target)


def fastest_continuous(mot, N, eta, J_shaft, T_load_shaft, theta_shaft, V, I_lim, w_cap,
                       I_rms_max=None):
    """Fastest bang-bang move whose RMS current stays <= I_rms_max (default I_cont),
    found by lowering the current limit."""
    I_rms_max = mot.I_cont if I_rms_max is None else I_rms_max
    best = rest_to_rest(mot, N, eta, J_shaft, T_load_shaft, theta_shaft, V, I_lim, w_cap)
    if best.ok and best.i_rms <= I_rms_max:
        return best
    lo, hi = 0.0, I_lim
    found = None
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        mv = rest_to_rest(mot, N, eta, J_shaft, T_load_shaft, theta_shaft, V, mid, w_cap)
        if mv.ok and mv.i_rms <= I_rms_max:
            found, lo = mv, mid
        else:
            hi = mid
    return found or Move(math.inf, math.nan, math.nan, 0.0, False)


def general_actuator_params(mot: DCMotor, N: float, eta: float):
    """gainprm[0], biasprm[2] of the MuJoCo 'general' actuator (ctrl = voltage, torque at shaft)."""
    return eta * N * mot.Kt / mot.R, -eta * N**2 * mot.Kt * mot.Ke / mot.R

