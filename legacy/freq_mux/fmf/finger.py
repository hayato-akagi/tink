"""Planar finger statics and tendon kinematics (quasi-static).

Finger lies along +x at q=0; flexion rotates segments toward +y.
Gravity points -y, so it tends to extend the joints (as specified).
Tendon j (one loop per joint) crosses joints 0..j; its moment arm is
pulley_radius at its own joint and pass_radius at the proximal ones.
Collar displacement x_j = sum_i Rm[j, i] * q_i  (positive = flex).
"""
from __future__ import annotations

import numpy as np

G = 9.81


def forward(q, lengths):
    psi = np.cumsum(q)
    pts = [np.zeros(2)]
    for l, a in zip(lengths, psi):
        pts.append(pts[-1] + l * np.array([np.cos(a), np.sin(a)]))
    return np.array(pts), psi


def actuator_torques(d, q, tip_force: float | None = None):
    """Joint torques (positive = flex) the tendons must supply to hold q."""
    F_tip = d.F_tip if tip_force is None else tip_force
    pts, psi = forward(q, d.lengths)
    nj = len(q)
    tau_ext = np.zeros(nj)
    for s in range(nj):  # gravity on segment s
        com = pts[s] + d.com_ratio[s] * (pts[s + 1] - pts[s])
        Fg = np.array([0.0, -d.masses[s] * G])
        for j in range(s + 1):
            r = com - pts[j]
            tau_ext[j] += r[0] * Fg[1] - r[1] * Fg[0]
    if F_tip:
        n_flex = np.array([-np.sin(psi[-1]), np.cos(psi[-1])])
        Ft = -F_tip * n_flex  # object pushes back against flexion
        for j in range(nj):
            r = pts[-1] - pts[j]
            tau_ext[j] += r[0] * Ft[1] - r[1] * Ft[0]
    return -tau_ext


def tendon_tensions(d, q, tip_force: float | None = None):
    """Net loop tension per tendon (positive = flexor side loaded)."""
    tau = actuator_torques(d, q, tip_force)
    return np.linalg.solve(d.Rm.T, tau)


def joints_from_collars(d, x):
    return np.linalg.solve(d.Rm, x)


def collars_from_joints(d, q):
    return d.Rm @ q
