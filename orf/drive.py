"""Power path: gear sizing (ring, pinion, inputs), dog clutch engagement,
reflected inertia and load at the drum. Lengths in mm unless noted, SI otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Lewis form factor Y (20 deg full depth, load at the tip), for sigma = F / (b m Y)
_LEWIS = {12: 0.245, 13: 0.261, 14: 0.277, 15: 0.290, 16: 0.296, 17: 0.303, 18: 0.309,
          19: 0.314, 20: 0.322, 22: 0.331, 24: 0.337, 26: 0.346, 28: 0.353, 30: 0.359,
          34: 0.371, 38: 0.384, 43: 0.397, 50: 0.409, 60: 0.422, 75: 0.435, 100: 0.447}


def lewis_Y(z: int, internal: bool = False) -> float:
    if internal:
        return 0.55            # internal gear teeth are thicker at the root (approximate)
    ks = sorted(_LEWIS)
    z = min(max(z, ks[0]), ks[-1])
    return float(np.interp(z, ks, [_LEWIS[k] for k in ks]))


def min_teeth_no_undercut(alpha_deg: float = 20.0) -> int:
    return math.ceil(2 / math.sin(math.radians(alpha_deg)) ** 2)


@dataclass
class RingSet:
    m: float
    z_ring: int
    z_small: int

    @property
    def r_ring(self):
        return self.m * self.z_ring / 2

    @property
    def r_small(self):
        return self.m * self.z_small / 2

    @property
    def center_distance(self):
        return self.m * (self.z_ring - self.z_small) / 2


def size_ring(m_candidates, r_center: float, r_ring_target: float, r_small_target: float,
              alpha_deg: float = 20.0):
    """For each module, integer teeth that keep the centre distance r_center
    exactly and come closest to the target pitch radii."""
    out = []
    for m in m_candidates:
        dz = 2 * r_center / m
        if abs(dz - round(dz)) > 1e-6:
            out.append(dict(m=m, ok=False, why="中心距離が歯数の整数で作れない"))
            continue
        dz = int(round(dz))
        z_s = int(round(2 * r_small_target / m))
        rs = RingSet(m, z_s + dz, z_s)
        out.append(dict(m=m, ok=True, z_ring=rs.z_ring, z_small=rs.z_small, r_ring=rs.r_ring,
                        r_small=rs.r_small, cd=rs.center_distance,
                        undercut=rs.z_small < min_teeth_no_undercut(alpha_deg)))
    return out


# ---------------------------------------------------------------- dog clutch
@dataclass
class DogResult:
    teeth: int
    N2: int
    pitch_deg: float
    p_immediate: float
    free_max_deg: float          # rotation at the clutch until it can drop in (worst)
    free_mean_deg: float
    joint_max_deg: float         # the same, as joint angle
    joint_mean_deg: float
    backlash_joint_deg: float
    t_snap_ms: float
    w_catch: float               # max relative speed at the clutch that still catches [rad/s]
    w_run: float                 # clutch speed at the target joint speed [rad/s]
    catches_at_speed: bool
    t_delay_jog_ms: float        # worst delay if started at the catch-safe jog speed
    T_clutch_2N: float           # largest clutch torque, fingertip 2 N [N·m]
    F_tooth_2N: float
    can_shift_under_2N: bool     # fork spring beats dog friction with 2 N at the fingertip
    T_clutch_grav: float
    can_shift_under_grav: bool


def dog_engagement(teeth: int, N2: int, d: dict, bc: dict, r_drum: float, r_joint: float,
                   w_drum_run: float, T_drum_2N: float, T_drum_grav: float, eta: float) -> DogResult:
    pitch = 360.0 / teeth
    cap = min(1.0, d["backlash_fraction"] + 2 * d["chamfer_fraction"])
    free_max = (1 - cap) * pitch
    free_mean = 0.5 * (1 - cap) * free_max          # P(tip-to-tip) * mean rotation
    to_joint = (r_drum / r_joint) / N2
    F_spring = bc["fork_spring_F0"]
    h = d["engage_depth"] * 1e-3
    t_snap = math.sqrt(2 * d["sleeve_mass"] * h / F_spring)
    w_catch = math.radians(cap * pitch) / t_snap
    w_run = w_drum_run * N2
    w_jog = 0.5 * w_catch
    T2 = T_drum_2N / (N2 * eta)
    Tg = T_drum_grav / (N2 * eta)
    r = d["mean_radius"] * 1e-3
    F_avail = bc["fork_spring_F0"] + bc["fork_spring_k"] * d["engage_depth"]
    return DogResult(teeth=teeth, N2=N2, pitch_deg=pitch, p_immediate=cap,
                     free_max_deg=free_max, free_mean_deg=free_mean,
                     joint_max_deg=free_max * to_joint, joint_mean_deg=free_mean * to_joint,
                     backlash_joint_deg=d["backlash_fraction"] * pitch * to_joint,
                     t_snap_ms=t_snap * 1e3, w_catch=w_catch, w_run=w_run,
                     catches_at_speed=w_run <= w_catch,
                     t_delay_jog_ms=math.radians(free_max) / w_jog * 1e3,
                     T_clutch_2N=T2, F_tooth_2N=T2 / r,
                     can_shift_under_2N=d["mu"] * T2 / r < F_avail,
                     T_clutch_grav=Tg, can_shift_under_grav=d["mu"] * Tg / r < F_avail)


# ---------------------------------------------------------------- finger inertia
def joint_inertias(finger) -> np.ndarray:
    """Inertia of the distal chain about each joint, straight finger [kg m^2].
    Segment s (length L[s]) starts at joint s; ABD (L = 0) sits abd_offset behind MCP."""
    L = finger.lengths
    J = np.zeros(finger.n)
    for i in range(finger.n):
        x0 = finger.abd_offset if L[i] == 0 else 0.0
        for s in range(i, finger.n):
            if L[s] == 0:
                continue
            start = x0 + sum(L[k] for k in range(i, s))
            com = start + finger.com_ratio[s] * L[s]
            J[i] += finger.masses[s] * (com**2 + L[s]**2 / 12)
    return J
