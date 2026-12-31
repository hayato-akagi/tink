"""Strength check of the printed parts (design 2 and the finger) by linear FEM.

  python -m cad.fem                  every part -> results/v2/fem.json
  python -m cad.fem cup bracket      these parts only (printed, nothing written)
Reads the STLs in cad/out/v2 and cad/out/finger (cad.build_v2, cad.build_finger). Needs the extra `fem`.

Loads (N, N mm), from results/checkpoint1/estimates.json and orf/v2_mech.py:
  service   the largest load of normal use: fingertip 2 N in the worst posture (tendon 25.75 N + pretension 3 N;
            drum 129 N mm; pinion tooth 42.1 N; centre gear 28.1 N), springs, the knock (7.5 N)
  jam       the writer motor held still at its current limit (44.5 mN m: rod 16.5 N) or stalled without a limit
  handling  5 N at the tip of a thin feature while putting it together (an assumption)
Isotropic PETG (E 2000, nu 0.38). Limits: 15 MPa as the project uses for gear teeth; across the printed layers 9 MPa
(0.6 of it: an assumption, not measured) for the parts whose build direction is known.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ALLOW, ALLOW_LAYER = 15.0, 9.0
T_DRUM, STRAND, PRE, JAM, KNOCK = 128.8, 28.75, 3.0, 16.5, 7.5
Z = (0, 0, 1)
R = np.hypot


def ang(x, y):
    return np.degrees(np.arctan2(y, x))


def near_ang(x, y, a, tol):
    return np.abs((ang(x, y) - a + 180) % 360 - 180) < tol


def flank(z_teeth, r0, r1, z0, z1, idx=(0,), sign=1, at=0.0):
    """One side of the teeth idx (counted from angle `at`) of a gear or a dog ring."""
    p = 360.0 / z_teeth

    def f(x, y, z, n):
        r = R(x, y)
        nt = (-n[:, 0] * y + n[:, 1] * x) / np.maximum(r, 1e-9)
        k = (r > r0) & (r < r1) & (z > z0) & (z < z1) & (sign * nt > 0.6)
        a = np.radians(ang(x, y) * z_teeth)
        c = math.degrees(math.atan2(np.sin(a[k]).mean(), np.cos(a[k]).mean())) / z_teeth if k.any() else 0.0   # where the flanks are, mod the pitch
        i = np.round((ang(x, y) - c) / p).astype(int) % z_teeth
        i0 = int(round((at - c) / p))
        return k & np.isin(i, [(i0 + j) % z_teeth for j in idx])
    return f


def bore(r, x0=0.0, y0=0.0, z0=-1e9, z1=1e9, tol=0.12):
    return lambda x, y, z, n: (np.abs(R(x - x0, y - y0) - r) < tol) & (z > z0) & (z < z1) & (np.abs(n[:, 2]) < 0.3)


def yhole(xj, r=1.75, tol=0.25, side=0, zc=0.0):
    """The wall of a hole along y (a finger joint's pin) at (xj, zc)."""
    def f(x, y, z, n):
        dx, dz = x - xj, z - zc
        q = R(dx, dz)
        inward = -(n[:, 0] * dx + n[:, 2] * dz) / np.maximum(q, 1e-9)
        return (np.abs(q - r) < tol) & (inward > 0.7) & ((side == 0) | (side * y > 0))
    return f


def F(*v):
    return ("force", v)


def cases():
    """part -> dict(h, spots, build, cases=[(name, kind, holds, loads)])."""
    c, s = math.cos, math.sin
    e45 = (c(math.pi / 4), s(math.pi / 4))
    C = {}
    # ---- writer (face 2, face 1)
    tab = lambda x, y, z, n: (x < -5.5) & (x > -5.75) & (z > 3.6) & (np.abs(y) < 2.3)
    star = lambda x, y, z, n: (z < -30.35) & (n[:, 2] < -0.9) & (R(x, y) < 12)
    slit = lambda x, y, z, n: (x > 9.5) & (np.abs(y - 3.2) < 0.05) & (np.abs(z) < 1.9) & (n[:, 1] < -0.9)
    C["cup"] = dict(h=2.5, spots=[((-9.8, 0, 3), 3.0, 0.45), ((-8.3, 5.7, 2.6), 1.5, 0.35), ((-8.3, -5.7, 2.6), 1.5, 0.35), ((11, 3, -5), 2.5, 0.5), ((19, 8, -32), 4, 0.8)], build=Z, cases=[
        ("舌の先を上へ 5 N", "handling", [(star, "xyz")], [(tab, F(0, 0, 5))]),
        ("舌の先を横へ 5 N", "handling", [(star, "xyz")], [(tab, F(0, 5, 0))]),
        ("戻しばね 0.47 N", "service", [(star, "xyz")], [(tab, F(0.47, 0, 0))]),
        ("押し棒の横の力 21 N（反映の詰まり）", "jam", [(star, "xyz")], [(slit, F(0, 21, 0))]),
        ("ゼネバのピン 6 N（モーター拘束）", "jam", [(lambda x, y, z, n: (z > -26) & (z < -22), "xyz")],
         [(lambda x, y, z, n: (R(x, y) > 17) & (z < -30.3) & near_ang(x, y, 22.5, 7) & (n[:, 1] * c(0.3927) - n[:, 0] * s(0.3927) > 0.8), F(-6 * s(0.3927), 6 * c(0.3927), 0))])])
    pn = math.radians(300)
    px, py = 9.5 * c(pn), 9.5 * s(pn)
    # the tooth's push F (radial 16.5, tangential 21, at z 0.4) bears on the spigot's far side (z 11.75) and tips the ring onto the
    # plate's underside over its rim (near side) and hook under it (292.5 deg); the lock pins in the grooves stop it turning
    ft_, tq = math.hypot(16.5, 21), 45 + math.degrees(math.atan2(21, 16.5))
    uq = (c(math.radians(tq)), s(math.radians(tq)))
    TIP = ft_ * 11.35 / 28.0
    far = lambda x, y, z, n: (R(x, y) > 15.0) & near_ang(x, y, 240, 10) & (z > 9.8)     # the loads balance: this only keeps it from drifting
    grooves = lambda x, y, z, n: (z > 9.8) & (z < 11.15) & (np.abs(n[:, 2]) < 0.3) & (R(x, y) > 9) & (R(x, y) < 15.05) & np.any([near_ang(x, y, m - 5, 14) for m in (0, 90, 180, 270)], axis=0)
    C["ring"] = dict(h=1.8, spots=[((px, py, 12.7), 2.2, 0.4), ((14 * e45[0], 14 * e45[1], 3), 4, 0.6), ((11 * e45[0], 11 * e45[1], 9), 3, 0.6)], build=(0, 0, -1), cases=[
        ("ピンの先 5 N", "handling", [(bore(5.3, z0=9.7, tol=0.05), "xyz")], [(lambda x, y, z, n: (R(x - px, y - py) < 1.6) & (z > 16) & (z < 18.9), F(5 * s(pn), -5 * c(pn), 0))]),
        ("歯：押し棒 半径 16.5・接線 21 N（電流制限）", "jam", [(far, "xyz")],
         [(lambda x, y, z, n: near_ang(x, y, 45, 25) & (z < 1.9) & (n[:, 0] * e45[0] + n[:, 1] * e45[1] < -0.3) & (R(x, y) < 17), F(16.5 * e45[0] - 21 * e45[1], 16.5 * e45[1] + 21 * e45[0], 0)),
          (grooves, ("torque", -267.0, (0, 0))),                       # the push's moment (at r 14.0)
          (lambda x, y, z, n: bore(5.3, z0=9.7, tol=0.05)(x, y, z, n) & near_ang(x, y, tq + 180, 60), F(-ft_ * uq[0], -ft_ * uq[1], 0)),
          (lambda x, y, z, n: (z > 13.75) & (R(x, y) > 13.2) & near_ang(x, y, tq, 12) & (n[:, 2] > 0.9), F(0, 0, -TIP)),
          (lambda x, y, z, n: (z < 9.75) & (z > 9.65) & (R(x, y) > 14.0) & near_ang(x, y, 292.5, 6) & (n[:, 2] < -0.9), F(0, 0, TIP))])])
    C["cam"] = dict(h=0.8, build=Z, cases=[("押し棒 16.5 N（電流制限）", "jam", [(bore(3.25), "xyz")], [(lambda x, y, z, n: (x < -8) & (np.abs(n[:, 2]) < 0.3), F(JAM, 0, 0))])])
    C["rod"] = dict(h=0.6, build=(0, 1, 0), cases=[
        ("先に 軸 16.5・横 21 N（電流制限）", "jam", [(lambda x, y, z, n: (x < 5.05) & (x > 4.9) & (n[:, 0] < -0.9), "xz"), (lambda x, y, z, n: (x > 9.0) & (x < 10.2) & (np.abs(y) > 2.95), "y"), (lambda x, y, z, n: (x > 5.2) & (x < 6.2) & (np.abs(y) > 2.95), "y")],
         [(lambda x, y, z, n: (x > 11) & (np.abs(z) < 1.5) & (n[:, 0] > 0.4), F(-16.5, -21, 0))]),
        ("ばねの舌 5 N", "handling", [(lambda x, y, z, n: x > 8, "xyz")], [(lambda x, y, z, n: (x < 1.0) & (n[:, 0] < -0.9), F(-5, 0, 0))]),
        ("ばねの舌 上へ 5 N", "handling", [(lambda x, y, z, n: x > 8, "xyz")], [(lambda x, y, z, n: (x < 1.0) & (n[:, 0] < -0.9), F(0, 0, 5))])])
    C["g1"] = dict(h=1.6, spots=[((18, 0, -39), 2.5, 0.3)], build=Z, cases=[("歯 9.3 N（モーター拘束）", "jam", [(lambda x, y, z, n: R(x, y) < 3.35, "xyz")], [(flank(36, 17.8, 18.7, -41.4, -36.6), F(0, -9.3, 0))])])
    gp = lambda x, y, z, n: (z > -34.4) & (z < -30.5) & (np.abs(n[:, 2]) < 0.3) & (R(x, y) > 6.5)
    C["g2"] = dict(h=0.9, spots=[((6, 0, -39), 2, 0.3)], build=Z, cases=[
        ("歯 9.3 N（モーター拘束）", "jam", [(lambda x, y, z, n: (R(x, y) < 3.35) & (z < -36.5), "xyz")], [(flank(12, 5.8, 6.7, -42.4, -36.4), F(0, -9.3, 0))]),
        ("ゼネバのピン 6 N（モーター拘束）", "jam", [(lambda x, y, z, n: (R(x, y) < 3.35) & (z < -36.5), "xyz")], [(gp, F(0, 6, 0)), ]),
        ("ゼネバのピン 6 N（90°向き）", "jam", [(lambda x, y, z, n: (R(x, y) < 3.35) & (z < -36.5), "xyz")], [(gp, F(6, 0, 0))])])
    gx = gy = 24 * e45[0]
    tw = lambda a, b: (lambda x, y, z, n: (R(x - gx, y - gy) < 1.7) & (z > a) & (z < b) & (np.abs(n[:, 2]) < 0.3))
    rim = lambda x, y, z, n: R(x, y) > 38.2
    C["writer_plate"] = dict(h=3.0, spots=[((gx, gy, -53.8), 4, 0.6), ((0, 0, -56), 6, 0.8)], build=Z, cases=[
        ("G2 の柱 12 N（モーター拘束）", "jam", [(rim, "xyz")], [(tw(-46, -42.5), F(18, 0, 0)), (tw(-52.9, -49), F(-6, 0, 0))]),
        ("モーターの反力 167 N·mm（拘束）", "jam", [(rim, "xyz")], [(lambda x, y, z, n: (R(np.abs(x) - 4.5, y) < 0.95) & (np.abs(n[:, 2]) < 0.3), ("torque", 167, (0, 0)))])])
    # ---- commit ring's frame
    hk = math.radians(22.5)

    lip = lambda x, y, z, n: (R(x, y) < 14.1) & (R(x, y) > 13.9) & (z < 9.35) & (np.abs(n[:, 2]) < 0.3)
    arms = lambda x, y, z, n: R(x, y) > 30
    sp7 = lambda x, y, z, n: (np.abs(R(x, y) - 5.0) < 0.05) & (np.abs(n[:, 2]) < 0.3)
    # on the mid tube's shelves (r 18.1 out, +-7.4) where it is pulled down (far side), under the case ears' feet (r 4.45) where it is pushed up
    shelf = lambda x, y, z, n: (np.abs(z - 14.1) < 0.05) & (n[:, 2] < -0.9) & (R(x, y) < 33) & np.any([(x * c(q) + y * s(q) > 18.1) & (np.abs(y * c(q) - x * s(q)) < 7.4) for q in np.radians([225, 315])], axis=0)
    ears = lambda x, y, z, n: (np.abs(z - 15.6) < 0.05) & (n[:, 2] > 0.9) & np.any([R(x - 22.34 * c(q), y - 22.34 * s(q)) < 4.4 for q in np.radians([36, 54, 126, 144])], axis=0)
    C["plate"] = dict(h=1.5, spots=[((16 * c(hk), 16 * s(hk), 12), 4, 0.4), ((8, -16.6, 14.8), 3.0, 0.4), ((10.5, -14.5, 14.8), 3.0, 0.4), ((-8, 16.6, 14.8), 3.0, 0.4), ((8, 16.6, 14.8), 3.0, 0.4)], build=(0, 0, -1), cases=[
        ("リングの軸：歯の力 26.7 N で傾くリング（電流制限）", "jam", [(arms, "xyz"), (shelf, "z"), (ears, "z")],
         [(lambda x, y, z, n: sp7(x, y, z, n) & near_ang(x, y, tq + 180, 60) & (z < 13.6), F(ft_ * uq[0], ft_ * uq[1], 0)),
          (lambda x, y, z, n: (np.abs(z - 14.1) < 0.05) & (n[:, 2] < -0.9) & (R(x, y) > 13.4) & (R(x, y) < 14.4) & near_ang(x, y, tq, 12), F(0, 0, TIP)),
          (lambda x, y, z, n: (np.abs(z - 9.4) < 0.05) & (n[:, 2] > 0.9) & (R(x, y) < 15.1) & near_ang(x, y, 292.5, 8), F(0, 0, -TIP))]),
        ("つめの先 5 N", "handling", [(arms, "xyz")], [(lambda x, y, z, n: lip(x, y, z, n) & near_ang(x, y, 22.5, 15), F(5 * c(hk), 5 * s(hk), 0))])])
    C["lock_pin"] = dict(h=0.4, build=Z, cases=[
        ("先の板 3 N（予約ばね 1.52 の 2倍）", "service", [(lambda x, y, z, n: (x < 15.5) & (np.abs(y) > 1.45), "xyz")], [(lambda x, y, z, n: (x > 17.4) & (n[:, 2] < -0.9), F(0, 0, 3))]),
        ("足 8.4 N（電流制限）", "jam", [(lambda x, y, z, n: (x < 15.5) & (np.abs(y) > 1.45), "xyz")], [(lambda x, y, z, n: (z > 9.7) & (np.abs(n[:, 2]) < 0.3), F(8.4, 0, 0))])])
    # ---- module
    three = (0, 3, 7)                                                   # 3 of the 10 dogs carry it all (print errors)
    ears = lambda x, y, z, n: (np.abs(y) > 11) & (x < -4) & (z > 14.0) & (z < 17.7) & (np.abs(n[:, 2]) > 0.9)
    C["case"] = dict(h=1.8, spots=[((0, 0, -3.5), 9.5, 0.65), ((-7, 10, 17), 3, 0.6), ((-7, -10, 17), 3, 0.6)], build=Z, cases=[
        ("OFF の保持 129 N·mm（爪 3枚）＋軸の横 7 N", "service", [(ears, "xyz")],
         [(flank(10, 5.3, 7.1, -5.1, -3.65, three), ("torque", -T_DRUM, (0, 0))), (bore(3.15, z0=-3.6, z1=-2.1), F(0, -7, 0))])])
    C["input"] = dict(h=0.8, spots=[((6, 0, -25), 3, 0.35)], build=Z, cases=[
        ("爪 129 N·mm（3枚）", "service", [(lambda x, y, z, n: (R(x, y) > 5) & (z < -21), "xyz")], [(flank(10, 5.3, 7.1, -15.1, -13.75, three), ("torque", -T_DRUM, (0, 0)))]),
        ("ピニオンの歯 42.1 N（4関節が同時に最大）", "service", [(lambda x, y, z, n: (R(x, y) < 2.7) & (z < -22), "xyz")], [(flank(12, 6.1, 6.9, -29.9, -21.1), F(0, -42.1, 0))])])
    # the ring gear floats between its meshes: held on the four input gears' teeth, driven by the pinion at 225 deg
    pi_ = math.radians(225)
    held = lambda x, y, z, n: np.any([flank(64, 31.3, 32.3, -29.9, -21.1, sign=-1, at=a)(x, y, z, n) for a in (0, 90, 180, 270)], axis=0)
    ft, fr = 42.1, 42.1 * math.tan(math.radians(25))
    C["ring_gear"] = dict(h=1.8, spots=[((32.3 * c(q), 32.3 * s(q), -25.5), 3.0, 0.35) for q in (pi_, math.pi, 1.5 * math.pi)], build=Z, cases=[   # fine at the held teeth beside it too
        ("ピニオンの歯から 42.1 N（4関節が同時に最大）", "service", [(held, "xyz")],
         [(flank(64, 31.3, 32.3, -29.9, -21.1, sign=1, at=225.0), F(ft * s(pi_) + fr * c(pi_), -ft * c(pi_) + fr * s(pi_), 0))])])
    C["transfer_center"] = dict(h=1.8, spots=[((17, 0, -94.5), 2.5, 0.35)], build=Z, cases=[
        ("歯 28.1 N（4関節が同時に最大）", "service", [(lambda x, y, z, n: R(x, y) < 3.1, "xyz")], [(flank(34, 16.8, 17.7, -97.9, -91.1), F(0, -28.1, 0))])])
    C["transfer_lay"] = dict(h=1.2, spots=[((9, 0, -94.5), 2.5, 0.35)], build=Z, cases=[
        ("歯 28.1 N（4関節が同時に最大）", "service", [(lambda x, y, z, n: (R(x, y) < 4.75) & (z < -97.1) & (np.abs(n[:, 2]) < 0.3), "xyz")], [(flank(18, 8.8, 9.7, -97.9, -91.1), F(0, -28.1, 0))])])
    drum = lambda x, y, z, n: (np.abs(R(x, y) - 4.75) < 0.1) & (z > 24) & (z < 28) & (y < -1)
    C["output"] = dict(h=0.9, spots=[((0, 0, 29.6), 2.6, 0.3), ((0, 0, -3.7), 3.5, 0.4)], build=Z, cases=[
        ("腱 28.75 N の横引き＋129 N·mm", "service",
         [(lambda x, y, z, n: (z < -8) & (z > -14) & (np.abs(n[:, 2]) < 0.3), "xyz")],                 # the two bearings as forces that balance the pull (drum z 26, disc -2.85, bracket 33)
         [(lambda x, y, z, n: (z > 31.7) & (z < 34.2) & (np.abs(n[:, 2]) < 0.3) & (R(x, y) < 2.55) & (y > 0.5), F(0, -25.5, 0)),
          (lambda x, y, z, n: (z > -3.6) & (z < -2.1) & (np.abs(n[:, 2]) < 0.3) & (y > 0.5), F(0, -6.2, 0)), (drum, F(0, STRAND + PRE, 0)), (lambda x, y, z, n: (np.abs(R(x, y) - 4.75) < 0.1) & (z > 24) & (z < 28), ("torque", T_DRUM, (0, 0)))])])
    C["sleeve"] = dict(h=0.6, build=Z, cases=[("爪 129 N·mm（3枚）", "service", [(lambda x, y, z, n: R(x, y) < 3.7, "xyz")], [(flank(10, 5.3, 7.1, -11.6, -10.3, three), ("torque", T_DRUM, (0, 0)))])])
    C["shifter"] = dict(h=0.35, build=Z, cases=[("軸 1.52 N（予約ばね）", "service", [(lambda x, y, z, n: (R(x, y) < 7.0) & (n[:, 2] < -0.9) & ~near_ang(x, y, 225, 14), "xyz")], [(lambda x, y, z, n: (R(x, y) > 7.6) & (n[:, 2] > 0.9), F(0, 0, -1.52))])])
    notch = lambda x, y, z, n: (x > -8.7) & (x < -7.3) & (np.abs(y) < 1.75) & (z > 7) & (z < 12.4) & (R(x, y) < 8.7) & (np.abs(n[:, 2]) > 0.9)
    C["fork"] = dict(h=0.6, build=None, cases=[
        ("柱の上のあご 1.52 N（予約ばね）", "service", [(notch, "xyz")], [(lambda x, y, z, n: (z > 19.0) & (z < 19.7) & (n[:, 2] < -0.5), F(0, 0, 1.52))]),
        ("シフタの窓 1.52 N（予約ばね）", "service", [(notch, "xyz")], [(lambda x, y, z, n: (z > -8.75) & (z < -8.4) & (n[:, 2] > 0.9), F(0, 0, -1.52))]),
        ("シフタの窓 5 N", "handling", [(notch, "xyz")], [(lambda x, y, z, n: (z > -8.75) & (z < -8.4) & (n[:, 2] > 0.9), F(0, 0, -5))])])
    C["slider"] = dict(h=0.6, build=None, cases=[(f"ピン {a} N（{b}）", k, [(lambda x, y, z, n: R(x, y) > 8.73, "xyz")], [(lambda x, y, z, n: (y < 5.2) & (np.abs(n[:, 1]) < 0.3), F(-a, 0, 0.2 * a))])
                                                 for a, b, k in ((KNOCK, "ノック", "service"), (JAM, "電流制限", "jam"))])

    def slot(x, y, z, n):
        t = np.clip((6.6 - z) / 2.381, -0.1, 3.7)
        q = R(x - (26.5 - t), z - (6.6 - 2.381 * t))
        u = np.abs((x - 26.5) * 2.381 + (6.6 - z)) / math.hypot(2.381, 1)
        return (y > 3.6) & (np.abs(n[:, 1]) < 0.3) & (np.minimum(q, u) < 1.78) & (z > -1.8) & (n[:, 0] < -0.6)
    C["button"] = dict(h=0.45, build=None, cases=[(f"押し棒 {a} N（{b}）", k, [(slot, "xyz"), (lambda x, y, z, n: (x < 18.9) & (np.abs(y) > 2.4) & (y < 2.6), "y")], [(lambda x, y, z, n: (x < 13.55) & (n[:, 0] < -0.9), F(a, 0, 0))])
                                                 for a, b, k in ((KNOCK, "ノック", "service"), (JAM, "電流制限", "jam"))])
    from orf.v2_mech import V2, pulley_spots
    sp = pulley_spots(V2())
    pl = lambda i: (lambda x, y, z, n: (R(y - 8.4, z - sp[i][1]) < 0.56) & (np.abs(x - sp[i][0]) < 2.7) & (np.abs(n[:, 0]) < 0.3))
    pil = lambda x, y, z, n: (R(x + 7.93, np.abs(y) - 13.13) < 2.2) & (np.abs(n[:, 2]) > 0.9)
    br = [(lambda x, y, z, n: (np.abs(R(x, y) - 2.65) < 0.1) & (y > 0) & (z > 31.7), F(0, 25, 0))]
    C["bracket"] = dict(h=1.2, spots=[((q[0], 8.4, 31), 3.0, 0.4) for q in sp] + [((-8, 11, 32), 4, 0.6), ((-8, -11, 32), 4, 0.6)], build=(0, 0, -1), cases=[
        (f"滑車{'t' if i == 0 else 'b'}を 28.75 N の腱が引く", "service", [(pil, "xyz")], [(pl(i), F(0, -STRAND, STRAND)), (pl(1 - i), F(0, -PRE, PRE))] + br) for i in (0, 1)])
    # ---- collars
    C["input_collar"] = dict(h=0.8, build=Z, cases=[
        ("入力歯車の軸の横の力 23.7 N（1関節の最大）", "service", [(lambda x, y, z, n: (np.abs(R(x, y) - 8.95) < 0.05) & (z > -19.1), "xyz")],
         [(lambda x, y, z, n: (np.abs(y - 3.15) < 0.05) & (np.abs(x) < 1.5) & (np.abs(n[:, 2]) < 0.3), F(0, 21.5, 0)), (lambda x, y, z, n: bore(3.15, tol=0.05)(x, y, z, n) & near_ang(x, y, 180, 40), F(-10, 0, 0))]),
        ("軸方向に 5 N", "handling", [(lambda x, y, z, n: (np.abs(z + 19.2) < 0.02) & (n[:, 2] > 0.9) & (R(x, y) > 9.1), "xyz")], [(lambda x, y, z, n: (z < -20.65) & (R(x, y) < 6.5), F(0, 0, 5))])])
    C["pinion_collar"] = dict(h=0.7, build=Z, cases=[
        ("ピニオンが上へ 5 N", "handling", [(lambda x, y, z, n: (np.abs(z + 19.2) < 0.02) & (n[:, 2] > 0.9) & (R(x + 7.615, np.abs(y) - 18.385) < 10.6), "xyz")], [(lambda x, y, z, n: (z < -20.65) & (R(x, y) < 6.5), F(0, 0, 5))])])
    C["lay_collar"] = dict(h=1.0, build=Z, cases=[
        ("中心の歯車が上へ 5 N（つばの縁）", "handling", [(lambda x, y, z, n: z > -57.25, "xyz")], [(lambda x, y, z, n: (z < -90.65) & (x > 8.0), F(0, 0, 5))])])
    # ---- tubes and bulkheads
    b0 = lambda zb: (lambda x, y, z, n: (z < zb) & (n[:, 2] < -0.9))
    C["housing_mid"] = dict(h=3.0, crop=((0, 0, -14), (41, 41, 16)), spots=[((22.3 * e45[0], 22.3 * e45[1], 12), 6, 0.8), ((34 * e45[0], 34 * e45[1], 12), 6, 0.8)], build=Z, cases=[
        ("棚を 42 N で上へ（隣り合う受けが同時に最大）", "service", [(lambda x, y, z, n: ((z < -13.9) | (x < 0.01) | (y < 0.01)) & (R(x, y) > 36.9), "xyz")],
         [(lambda x, y, z, n: (z > 9) & (z < 13.5) & (n[:, 2] < -0.9) & (R(x - 22.3 * e45[0], y - 22.3 * e45[1]) < 6), F(0, 0, 42))])])
    for k, zb, zt in (("housing_writer", -100.9, -56.0), ("housing_motor", -186.9, -102.0)):
        C[k] = dict(h=3.5, build=Z, cases=[("動力の反力 478 N·mm ＋ 横 50 N（握る力の仮定）", "handling", [(b0(zb), "xyz")],
                                           [(lambda x, y, z, n, zt=zt: (z > zt) & (R(x, y) > 38), ("torque", 478, (0, 0))), (lambda x, y, z, n, zt=zt: (z > zt) & (R(x, y) > 38), F(50, 0, 0))])])
    m3 = lambda x, y, z, n: (R(np.abs(x) - 14 * e45[0], np.abs(y) - 14 * e45[1]) < 1.9) & (np.abs(n[:, 2]) < 0.3)
    C["gear_plate"] = dict(h=2.5, spots=[((9.9, 9.9, -101), 4, 0.8)], build=Z, cases=[("動力の反力 478 N·mm", "service", [(rim, "xyz")], [(m3, ("torque", 478, (0, 0)))])])
    # ---- finger: 2 N at the tip down or sideways, carried on through each joint's lugs
    def seg(L, W, ax, M, own):
        hold = [(yhole(0.0), "xyz")]
        pul = [(lambda x, y, z, n: (R(x, z) > 7.2) & (R(x, z) < 7.9) & (np.abs(y) < 0.5), "xyz")]
        a, b = yhole(L, side=1), yhole(L, side=-1)
        down = [(a, F(-ax / 2, 0, -1)), (b, F(-ax / 2, 0, -1))]
        side = [(a, F(-ax / 2 - M / (2 * W), 1, 0)), (b, F(-ax / 2 + M / (2 * W), 1, 0))]
        return [("指先 2 N（曲げの向き）、ピンで支える", "service", hold, down), ("指先 2 N（曲げの向き）、滑車で支える", "service", pul, down), ("指先 2 N（横）", "service", hold, side)]
    tip = lambda x, y, z, n: x > 18.5
    C["dist"] = dict(h=1.0, spots=[((3, 0, 0), 5, 0.6)], build=None, cases=[
        ("指先 2 N（曲げの向き）、ピンで支える", "service", [(yhole(0.0), "xyz")], [(tip, F(0, 0, -2))]),
        ("指先 2 N（曲げの向き）、滑車で支える", "service", [(lambda x, y, z, n: (R(x, z) > 7.2) & (R(x, z) < 7.9) & (np.abs(y) < 0.5), "xyz")], [(tip, F(0, 0, -2))]),
        ("指先 2 N（横）", "service", [(yhole(0.0), "xyz")], [(tip, F(0, 2, 0))])])
    C["mid"] = dict(h=1.2, spots=[((3, 0, 0), 5, 0.7), ((25, 0, 0), 5, 0.7)], build=None, cases=seg(25.0, 5.5, 11.1, 40.0, 10.2))
    C["prox"] = dict(h=1.4, spots=[((3, 0, 0), 5, 0.8), ((45, 0, 0), 5, 0.8)], build=None, cases=seg(45.0, 6.5, 27.3, 90.0, 19.6))
    ab = lambda x, y, z, n: (np.abs(R(x, y) - 1.55) < 0.2) & (np.abs(n[:, 2]) < 0.3)
    ya, yb = yhole(13.0, side=1), yhole(13.0, side=-1)
    C["yoke"] = dict(h=1.1, spots=[((13, 0, 0), 5, 0.7), ((0, 0, 7), 4, 0.6), ((0, 0, -9), 4, 0.6)], build=None, cases=[
        ("指先 2 N（曲げの向き）＋腱 53 N", "service", [(ab, "xyz")], [(ya, F(-26.5, 0, -1)), (yb, F(-26.5, 0, -1))]),
        ("指先 2 N（横）＋腱 53 N", "service", [(ab, "xyz")], [(ya, F(-26.5 - 180 / 13, 1, 0)), (yb, F(-26.5 + 180 / 13, 1, 0))])])
    pt, pb = (lambda x, y, z, n: ab(x, y, z, n) & (z > 0)), (lambda x, y, z, n: ab(x, y, z, n) & (z < 0))
    C["palm"] = dict(h=3.0, spots=[((-3, 0, 9), 6, 0.8), ((-3, 0, -11), 6, 0.8)], build=None, cases=[
        ("指先 2 N（曲げの向き）＋腱 85 N", "service", [(lambda x, y, z, n: x < -64.9, "xyz")], [(pt, F(-42.5 + 10.5, 0, -1)), (pb, F(-42.5 - 10.5, 0, -1))]),
        ("指先 2 N（横）＋腱 85 N", "service", [(lambda x, y, z, n: x < -64.9, "xyz")], [(pt, F(-42.5, 1, 0)), (pb, F(-42.5, 1, 0))])])
    return C


NOT_DONE = {"wrist_plate": "手首の板：腱が通るだけで、外筒への付け方が決まっていないため、荷重を決められない"}


def stl_of(name, base=None):
    for d in ([pathlib.Path(base)] if base else [ROOT / "cad" / "out" / "v2", ROOT / "cad" / "out" / "finger"]):
        if (d / f"{name}.stl").exists():
            return d / f"{name}.stl"
    raise FileNotFoundError(name)


def crop_box(P, T, lo, hi):
    import manifold3d as m3
    a = m3.Manifold(m3.Mesh(P.astype(np.float32), T.astype(np.uint32)))
    if a.status() != m3.Error.NoError:
        raise ValueError(f"not a closed solid: {a.status()}")
    o = (a ^ m3.Manifold.cube(tuple(float(b - a_) for a_, b in zip(lo, hi))).translate(tuple(map(float, lo)))).to_mesh()
    return np.asarray(o.vert_properties)[:, :3].astype(float), np.asarray(o.tri_verts).astype(int)


def run_part(a):
    name, base, fine = a
    from cad.fem_solve import Model, read_surface, summary, tet_mesh
    t0, d = time.time(), cases()[name]
    try:
        P, T = read_surface(stl_of(name, base))
        if "crop" in d:
            P, T = crop_box(P, T, *d["crop"])
        X, E = tet_mesh(P, T, d["h"] * fine, [(c, r, h * fine) for c, r, h in d.get("spots", ())], threads=1)
        M = Model(X, E)
    except Exception as ex:                                            # noqa: BLE001
        return name, dict(error=f"mesh: {ex!r}"[:300])
    out = dict(elements=len(E), cases=[])
    for nm, kind, hold, loads in d["cases"]:
        try:
            r = summary(M.solve(hold, loads), d["build"])
            lay = r.get("layer")
            r.update(name=nm, kind=kind, ok=bool(max(r["vm"], r["s1"]) <= ALLOW and (lay is None or lay <= ALLOW_LAYER)))
        except Exception as ex:                                        # noqa: BLE001
            r = dict(name=nm, kind=kind, error=repr(ex)[:300], ok=False)
        out["cases"].append(r)
        print(f"{name:15s} {nm}  {json.dumps({k: v for k, v in r.items() if k not in ('name',)}, ensure_ascii=False)}  {time.time() - t0:.0f} s", flush=True)
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--dir", help="read the STLs from here")
    ap.add_argument("--fine", type=float, default=1.0, help="scale every element size (0.7: a finer mesh, to see that the stress has settled)")
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--json", help="write the results here too (with parts given)")
    a = ap.parse_args()
    names = a.parts or list(cases())
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = "1"
    with mp.get_context("spawn").Pool(min(a.j, len(names))) as pool:
        res = dict(pool.imap_unordered(run_part, [(n, a.dir, a.fine) for n in names], chunksize=1))
    for n, r in res.items():
        if "error" in r:
            print(n, r["error"])
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    if not a.parts:
        write(res)


def write(res):
    out = ROOT / "results" / "v2"
    (out / "fem.json").write_text(json.dumps(dict(allow=ALLOW, allow_layer=ALLOW_LAYER, parts=res, not_done=NOT_DONE), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
