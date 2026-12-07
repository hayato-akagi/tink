"""Writer: cam, push rod, latch and bell crank forces; detent window; write
planning and timing. Lengths in mm, forces in N, torques in N·m, angles in rad.

Latch states: OFF = button out (towards the centre, the return spring's side),
ON = button held in by the heart cam. The bell crank turns the button's radial
travel into the sleeve's axial travel; a preloaded spring between fork and
sleeve lets the fork finish its travel when the dogs are tip-to-tip.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- cam
@dataclass
class Cam:
    r_base: float
    lift: float
    rise: float
    top: float
    fall: float
    law: str = "harmonic"

    @classmethod
    def from_config(cls, c: dict, lift: float | None = None, r_base: float | None = None) -> "Cam":
        return cls(r_base=c["base_radius"] if r_base is None else r_base,
                   lift=c["lift"] if lift is None else lift,
                   rise=math.radians(c["rise_deg"]), top=math.radians(c["top_dwell_deg"]),
                   fall=math.radians(c["fall_deg"]), law=c.get("law", "harmonic"))

    @property
    def dwell(self) -> float:
        """Half of the base dwell (the rest position is its centre, theta = 0)."""
        return 0.5 * (2 * math.pi - self.rise - self.top - self.fall)

    def _shape(self, u):
        if self.law == "cycloidal":
            return u - np.sin(2 * np.pi * u) / (2 * np.pi)
        return 0.5 * (1 - np.cos(np.pi * u))

    def y(self, theta):
        """Lift [mm] at cam angle theta in [0, 2 pi) measured from the rest position."""
        t = np.mod(np.asarray(theta, float), 2 * math.pi)
        t0 = self.dwell
        t1 = t0 + self.rise
        t2 = t1 + self.top
        t3 = t2 + self.fall
        y = np.zeros_like(t)
        m = (t >= t0) & (t < t1)
        y[m] = self.lift * self._shape((t[m] - t0) / self.rise)
        y[(t >= t1) & (t < t2)] = self.lift
        m = (t >= t2) & (t < t3)
        y[m] = self.lift * (1 - self._shape((t[m] - t2) / self.fall))
        return y

    def dy(self, theta, h: float = 1e-5):
        return (self.y(np.asarray(theta) + h) - self.y(np.asarray(theta) - h)) / (2 * h)

    def pressure_angle(self, theta):
        return np.arctan(self.dy(theta) / (self.r_base + self.y(theta)))


# ---------------------------------------------------------------- latch, bell crank, sleeve
@dataclass
class LatchTrain:
    b_off: float
    b_on: float
    b_bottom: float
    b_needed: float
    k_ret: float
    F0_ret: float
    fric: float
    ratio: float           # sleeve travel / button travel
    s_travel: float        # full sleeve travel (input engaged <-> case engaged)
    s_block: float         # sleeve travel at which the dog tips touch (gap g)
    k_fork: float
    F0_fork: float

    @classmethod
    def from_config(cls, mod: dict) -> "LatchTrain":
        L, d, bc = mod["latch"], mod["dog_clutch"], mod["bellcrank"]
        s_travel = d["engage_depth"] + d["gap"]
        return cls(b_off=L["button_off"], b_on=L["button_on"], b_bottom=L["bottom"],
                   b_needed=L["needed"], k_ret=L["return_spring_k"], F0_ret=L["return_spring_F0"],
                   fric=L["friction_factor"], ratio=s_travel / (L["button_on"] - L["button_off"]),
                   s_travel=s_travel, s_block=d["gap"], k_fork=bc["fork_spring_k"],
                   F0_fork=bc["fork_spring_F0"])

    def fork_force(self, xb: float, sleeve_stop: float) -> float:
        """Force in the fork spring when the button is at xb and the sleeve cannot
        go past sleeve_stop (measured from its OFF end, towards ON)."""
        s_fork = self.ratio * (xb - self.b_off)
        d = s_fork - sleeve_stop
        return self.F0_fork + self.k_fork * d if d > 0 else 0.0

    def button_force(self, xb: float, start_on: bool, tip_to_tip: bool) -> float:
        """Force the push rod needs to hold the button at xb during a knock."""
        F_ret = self.F0_ret + self.k_ret * (xb - self.b_off)
        if start_on:
            stop = self.s_travel                       # sleeve already in the input dogs
        else:
            stop = self.s_block if tip_to_tip else self.s_travel
        return self.fric * F_ret + self.ratio * self.fork_force(xb, stop)

    def return_margin(self) -> float:
        """Return spring force at OFF minus the fork spring reflected to the button
        when the sleeve is blocked tip-to-tip on the case side (ON -> OFF).
        Must be > 0 for the button to come all the way back to OFF."""
        d = self.s_travel - self.s_block               # sleeve stuck at the input end, fork wants 0
        return self.F0_ret - self.ratio * (self.F0_fork + self.k_fork * d)


# ---------------------------------------------------------------- knock (one reverse revolution)
def knock_profile(cam: Cam, rod: dict, latch: LatchTrain, start_on: bool, tip_to_tip: bool,
                  eta_cam: float, detent_T: float, detent_angle: float, drag_A: float,
                  reach_offset: float = 0.0, k_tip: float = 0.0, m: int = 3601):
    """Torque on the cam shaft over one knock revolution.

    The rod tip is at tip_rest + y + reach_offset (reach_offset is the position
    tolerance). With a compliant tip (k_tip > 0) the button stops at the bottom
    and the tip spring takes the rest of the stroke.
    Returns dict of arrays: theta, y, button position, rod force, torque, guide factor.
    """
    th = np.linspace(0, 2 * math.pi, m, endpoint=False)
    y = cam.y(th)
    dy = cam.dy(th)
    tanphi = dy / (cam.r_base + y)
    b0 = latch.b_on if start_on else latch.b_off
    tip = rod["tip_rest"] + y + reach_offset
    xb = np.clip(np.maximum(tip, b0), b0, latch.b_bottom)
    F = np.zeros_like(th)
    touching = tip >= b0
    for i in np.where(touching)[0]:
        F[i] = latch.button_force(xb[i], start_on, tip_to_tip)
        if tip[i] > latch.b_bottom:                    # rod pushes into the bottom stop
            over = tip[i] - latch.b_bottom
            F[i] = max(F[i], rod["tip_spring_force"] + k_tip * over) if k_tip > 0 else math.inf
    F = F + rod["return_spring"]
    # guide friction: lateral load F tan(phi) at distance a from the inner end of the guide
    a = np.maximum(rod["guide_inner"] - (cam.r_base + y), 0.0)
    L = rod["guide_outer"] - rod["guide_inner"]
    k = rod["mu_guide"] * np.abs(tanphi) * (2 * a + L) / L
    jam = bool(np.any(k >= 1))
    eta_guide = np.clip(1 - k, 1e-6, 1)
    with np.errstate(invalid="ignore"):
        T = F * np.maximum(dy, 0) * 1e-3 / (eta_cam * eta_guide)     # only the rise needs torque
    T = np.where(np.isfinite(F), np.nan_to_num(T, nan=0.0), np.inf)
    T_det = np.where(th < detent_angle, detent_T, 0.0)
    T_total = T + T_det + drag_A
    return dict(theta=th, y=y, xb=np.where(touching, xb, np.nan), F=F, T_cam=T, T=T_total,
                eta_guide=eta_guide, jam=jam, reaches=float(np.max(np.where(touching, xb, 0))))


def detent_torque(d: dict) -> tuple[float, float]:
    """(torque to move the cam out of the notch, angle of travel until the ball is out)."""
    beta = math.radians(d["notch_half_angle_deg"])
    phi = math.atan(d["mu"])
    T = d["spring_force"] * d["radius"] * 1e-3 * math.tan(beta + phi)
    r_ball = d["ball_diameter"] / 2
    out = r_ball * math.sin(beta) / d["radius"]              # rad of cam rotation until the ball is out
    return T, out


# ---------------------------------------------------------------- writer motor
@dataclass
class GearMotor:
    w0: float      # no-load output speed [rad/s]
    Ts: float      # stall torque [N·m]
    I0: float
    Is: float

    @classmethod
    def from_config(cls, m: dict) -> "GearMotor":
        return cls(w0=m["no_load_rpm"] * 2 * math.pi / 60, Ts=m["stall_torque"],
                   I0=m["I_noload"], Is=m["stall_current"])

    @property
    def Kt(self) -> float:
        return self.Ts / (self.Is - self.I0)

    def torque_at_current(self, I: float) -> float:
        return self.Kt * (I - self.I0)

    def speed(self, T):
        return self.w0 * np.clip(1 - np.asarray(T) / self.Ts, 0, None)

    def rev_time(self, theta, T) -> float:
        """Time for one revolution through a torque profile T(theta) (inertia neglected)."""
        w = self.speed(T)
        if np.any(w <= 0):
            return math.inf
        dth = np.diff(np.append(theta, 2 * math.pi))
        return float(np.sum(dth / w))


# ---------------------------------------------------------------- planning
def plan(turret: int, state: tuple, target: tuple, n: int = 4):
    """Sequence to go from latch states `state` to `target`, the turret facing
    module `turret`. The turret only moves forward: visit the modules to toggle
    in their cyclic order from the turret, which gives the fewest forward turns.
    Returns list of ('F', k) and ('K', module) steps and the final turret index."""
    todo = [(i - turret) % n for i in range(n) if state[i] != target[i]]
    steps = []
    pos = 0
    for d in sorted(todo):
        if d > pos:
            steps.append(("F", d - pos))
            pos = d
        steps.append(("K", (turret + d) % n))
    return steps, (turret + pos) % n


def sequence_time(steps, t_fwd_rev: float, t_knock: float, settle: float, reverse: float) -> float:
    t = 0.0
    prev = None
    for kind, k in steps:
        if prev is not None and prev != kind:
            t += reverse
        t += (k * t_fwd_rev if kind == "F" else t_knock) + settle
        prev = kind
    return t


def all_states(n: int = 4):
    return list(itertools.product([0, 1], repeat=n))
