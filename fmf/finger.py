"""Finger with 4 joints: ABD (side swing), MCP, PIP, DIP. Quasi-static model.

Frame: the finger points along +x at q = 0. The flexion joints rotate the
segments upward (+z); gravity is -z, so it extends them (spec 4.4). The ABD
axis is vertical (z), proximal to the MCP axis by abd_offset, so gravity puts
no torque on ABD.

Tendons: one loop per joint (row j of Rm drives joint j). A loop crossing a
proximal flexion axis passes it at pass_radius on opposite sides (flexor side
below, extensor side above), so the loop length is constant and the drive
coordinate picks up pass_radius * q_i: x_j = sum_i Rm[j, i] q_i.
A loop crossing the ABD axis goes through eyelets on that axis (split pivot
bosses leave the axis line free), so nominally Rm[j, ABD] = 0; with an eyelet
offset delta the worst case is +-delta (see eyelet_length_change).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass
class Finger:
    names: list
    flex: np.ndarray
    lengths: np.ndarray
    abd_offset: float
    masses: np.ndarray
    com_ratio: np.ndarray
    q_range: np.ndarray
    r: np.ndarray
    r_pass: float
    delta_abd: float
    F_tip: float
    T_design: float

    @classmethod
    def from_config(cls, f: dict) -> "Finger":
        return cls(names=list(f["joints"]), flex=np.array(f["flex"], bool),
                   lengths=np.array(f["lengths"], float), abd_offset=f["abd_offset"],
                   masses=np.array(f["masses"], float), com_ratio=np.array(f["com_ratio"], float),
                   q_range=np.radians(np.array(f["range_deg"], float)),
                   r=np.array(f["pulley_radius"], float), r_pass=f["pass_radius"],
                   delta_abd=f["abd_eyelet_offset"], F_tip=f["fingertip_force"],
                   T_design=f["design_tension"])

    @property
    def n(self) -> int:
        return len(self.names)

    def Rm(self, abd_coupling: float = 0.0) -> np.ndarray:
        """Moment-arm matrix Rm[tendon j, joint i]."""
        n = self.n
        R = np.zeros((n, n))
        for j in range(n):
            R[j, j] = self.r[j]
            for i in range(j):
                R[j, i] = self.r_pass if self.flex[i] else abd_coupling
        return R

    # ---- statics
    def joint_torques(self, q, tip_force: float | None = None) -> np.ndarray:
        """Torques (positive = flex / positive ABD) the tendons must supply to hold q
        against gravity and a fingertip force that resists the motion of every joint
        (pushes against flexion in the flexion plane, and sideways against ABD)."""
        F = self.F_tip if tip_force is None else tip_force
        q = np.asarray(q, float)
        fl = np.where(self.flex)[0]
        L = self.lengths[fl]
        psi = np.cumsum(q[fl])
        pts = [np.zeros(2)]
        for l, a in zip(L, psi):
            pts.append(pts[-1] + l * np.array([math.cos(a), math.sin(a)]))
        tau = np.zeros(self.n)
        for k, s in enumerate(fl):                     # gravity on each flexing segment
            com = pts[k] + self.com_ratio[s] * (pts[k + 1] - pts[k])
            Fg = np.array([0.0, -self.masses[s] * G])
            for kk in range(k + 1):
                rr = com - pts[kk]
                tau[fl[kk]] -= rr[0] * Fg[1] - rr[1] * Fg[0]
        if F:
            n_flex = np.array([-math.sin(psi[-1]), math.cos(psi[-1])])
            Ft = -F * n_flex
            for kk in range(len(fl)):
                rr = pts[-1] - pts[kk]
                tau[fl[kk]] -= rr[0] * Ft[1] - rr[1] * Ft[0]
            reach = self.abd_offset + pts[-1][0]       # horizontal distance ABD axis -> tip
            for i in np.where(~self.flex)[0]:
                tau[i] += F * reach
        return tau

    def tensions(self, q, tip_force: float | None = None, abd_coupling: float = 0.0) -> np.ndarray:
        """Net loop tension per tendon (positive = the side that flexes is loaded)."""
        return np.linalg.solve(self.Rm(abd_coupling).T, self.joint_torques(q, tip_force))

    def max_tensions(self, tip_force: float | None = None, n: int = 7) -> np.ndarray:
        """Largest |tension| of each tendon over a grid of the joint ranges."""
        grids = [np.linspace(lo, hi, n) for lo, hi in self.q_range]
        best = np.zeros(self.n)
        for q in np.stack(np.meshgrid(*grids), -1).reshape(-1, self.n):
            best = np.maximum(best, np.abs(self.tensions(q, tip_force)))
        return best

    # ---- kinematics
    def drive_from_joints(self, q, abd_coupling: float = 0.0):
        return self.Rm(abd_coupling) @ np.asarray(q, float)

    def joints_from_drive(self, x, abd_coupling: float = 0.0):
        return np.linalg.solve(self.Rm(abd_coupling), np.asarray(x, float))

    def drive_travel(self) -> np.ndarray:
        """(min, max) drive displacement of each tendon over the joint ranges [m]."""
        R = self.Rm()
        lo = np.where(R >= 0, R * self.q_range[:, 0], R * self.q_range[:, 1]).sum(1)
        hi = np.where(R >= 0, R * self.q_range[:, 1], R * self.q_range[:, 0]).sum(1)
        return np.stack([lo, hi], 1)


def eyelet_length_change(a: float, delta: float, d: float = 0.006) -> float:
    """Exact length change of a strand that passes an eyelet fixed to the palm at
    distance delta from the ABD axis and continues to a point on the yoke at
    distance d from the axis, when the yoke swings by a."""
    L0 = math.hypot(d, delta)
    L = math.hypot(d * math.cos(a), d * math.sin(a) - delta)
    return L - L0
