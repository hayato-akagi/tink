"""Writer motor gear ratio: time per turn against torque margins (HP 6V series).

For each ratio of parts.writer_motor_options, with the checkpoint-1 torque
profiles (forward = indexing through the Geneva, reverse = knock):
  - time for one forward turn and one knock turn (quasi-static, speed-torque line)
  - Geneva inertia: the turret torque grows with the square of the speed
  - current limit window: the torque at the limit must cover the knock with the
    safety factor and stay under the one-way B rating (Md)

    python -m analysis.writer_speed   -> results/checkpoint2/writer_speed.csv
"""
from __future__ import annotations

import csv
import math

import numpy as np

from .geneva import Geneva
from .params import RESULTS_DIR, load_config
from .writer import Cam, GearMotor, LatchTrain, detent_torque, knock_profile

OUT = RESULTS_DIR / "checkpoint2"
KGCM = 0.0980665


def options(cfg):
    o = cfg["parts"]["writer_motor_options"]
    c = o["common"]
    for r in o["list"]:
        yield r, GearMotor(w0=r["no_load_rpm"] * 2 * math.pi / 60, Ts=r["stall_kgcm"] * KGCM,
                           I0=c["I_noload"], Is=c["stall_current"])


def analyse(cfg=None, ratios=None):
    cfg = cfg or load_config()
    parts, wr, mod = cfg["parts"], cfg["writer"], cfg["module"]
    G = Geneva.from_config(wr["geneva"])
    d1, d2 = G.ratios()
    latch = LatchTrain.from_config(mod)
    rod = wr["push_rod"]
    det_T, det_ang = detent_torque(wr["detent"])
    ow = parts["one_way"]
    cam = Cam.from_config(wr["cam"], lift=wr["cam"]["lift_proposed"])
    tw = wr["turret"]
    SF = wr["timing"]["safety_factor_torque"]
    g12 = wr["gears_G1G2"]
    up = g12.get("teeth_G1", g12["teeth"]) / g12.get("teeth_G2", g12["teeth"])   # driver turns per motor turn
    th = np.linspace(0, 2 * math.pi, 3601, endpoint=False)                    # motor angle
    in_index = np.abs(np.mod(up * th, 2 * math.pi) - math.pi) <= G.half_window   # pi/4 for 4 slots
    prof = [knock_profile(cam, rod, latch, son, False, wr["cam"]["efficiency"], det_T, det_ang, ow["drag_torque"],
                          0.0, rod["tip_spring_k"]) for son in (False, True)]
    T_knock = max(float(np.max(p["T"])) for p in prof)
    rows = []
    for r, gm in options(cfg):
        if ratios is not None and r["ratio"] not in ratios:
            continue
        # forward: the turret accelerates through the Geneva; J w^2 d2 at the motor speed
        def t_fwd_at(w):
            T_idx = (tw["friction_torque"] + tw["J"] * (up * w)**2 * d2) * d1 * up / 0.9
            T = ow["drag_torque"] + wr["ratchet"]["pawl_drag_torque"] + np.where(in_index, T_idx, 0)
            return gm.rev_time(th, T), float(np.max(T))
        w = gm.w0
        for _ in range(30):                                        # the speed sets the inertia torque
            t_f, T_f = t_fwd_at(w)
            w_new = 2 * math.pi / t_f if math.isfinite(t_f) else 0.0
            if abs(w_new - w) < 1e-3:
                break
            w = 0.5 * (w + w_new)
        t_k = max(gm.rev_time(p["theta"], p["T"]) for p in prof)
        I_lo = gm.I0 + SF * T_knock / gm.Kt                       # limit high enough for the knock
        I_hi = gm.I0 + ow["Md"] / gm.Kt                            # low enough for one-way B
        rows.append(dict(
            ratio=r["ratio"], product=r["product"], g12=up, t_index_s=t_f / up, no_load_rpm=r["no_load_rpm"], stall_mNm=gm.Ts * 1e3,
            t_forward_s=t_f, t_knock_s=t_k, T_forward_peak_mNm=T_f * 1e3, T_knock_peak_mNm=T_knock * 1e3,
            margin_forward=gm.Ts / T_f, margin_knock=gm.Ts / T_knock,
            I_limit_min_A=I_lo, I_limit_max_A=I_hi, limit_window_ok=I_lo <= I_hi,
            ok=math.isfinite(t_f) and math.isfinite(t_k) and gm.Ts / T_f >= SF and gm.Ts / T_knock >= SF and I_lo <= I_hi,
            I_limit_A=0.5 * (I_lo + I_hi), cam_rest_window_deg=math.degrees(cam.dwell),
            stop_time_needed_ms=1e3 * cam.dwell / (2 * math.pi / min(t_f, t_k))))
    return rows
