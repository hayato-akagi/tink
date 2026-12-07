"""Checkpoint 1 (spec chapter 4): fit of the parts, writer forces, Geneva,
one-way clutches, dog clutch engagement, drive performance, write times, BOM.

    python -m analysis.checkpoint1   -> results/checkpoint1/*.csv, *.png, estimates.json
"""
from __future__ import annotations

import csv
import itertools
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orf.drive import dog_engagement, joint_inertias, lewis_Y, size_ring
from orf.finger import Finger
from orf.geneva import Geneva
from orf.layout import Layout
from orf.motor import DCMotor, fastest_continuous, rest_to_rest
from orf.params import RESULTS_DIR, load_config
from orf.writer import (Cam, GearMotor, LatchTrain, all_states, detent_torque, knock_profile, plan,
                        sequence_time)

OUT = RESULTS_DIR / "checkpoint1"
plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Noto Serif CJK JP", "DejaVu Sans"]


def write_csv(name, rows):
    rows = list(rows)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


def r3(x):
    return float(round(x, 3)) if isinstance(x, (float, np.floating)) else x


def main(cfg=None):
    cfg = cfg or load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    parts, wr, mod, fa, drv = cfg["parts"], cfg["writer"], cfg["module"], cfg["forearm"], cfg["drive"]
    finger = Finger.from_config(cfg["finger"])
    est = {}

    # ================================================================ 1. fit (geometry)
    rg = mod["ring_gear"]
    sizes = size_ring(rg["module_candidates"], mod["center_radius"], rg["pitch_radius_target"],
                      mod["pinion_and_input"]["pitch_radius_target"], rg["pressure_angle_deg"])
    write_csv("ring_gear_sizes.csv", [dict(s) for s in sizes])
    rings = next(s for s in sizes if s["ok"] and abs(s["m"] - rg["module"]) < 1e-9)
    lay = Layout(cfg, rings)
    checks = lay.checks()
    write_csv("geometry_checks.csv", checks)
    stack = lay.axial_stack()
    write_csv("axial_stack.csv", [dict(name=s["name"], z0=s["z0"], z1=s["z1"], length=s["length"]) for s in stack])
    total_len = stack[-1]["z1"]
    i_wm = next(i for i, s_ in enumerate(stack) if "書き込みモーター" in s_["name"])
    revolver_len = stack[-1]["z1"] - stack[i_wm]["z0"]          # writer motor .. drums
    est["fit"] = dict(ring=dict(m=rings["m"], z_ring=rings["z_ring"], z_small=rings["z_small"],
                                r_ring=rings["r_ring"], r_small=rings["r_small"]),
                      ng=[c["item"] for c in checks if not c["ok"]],
                      tight=[c["item"] for c in checks if c["ok"] and c["clearance"] < fa["clearance_tight"]
                             and c["limit"] > 0],
                      length_total_mm=total_len, length_revolver_mm=revolver_len)

    fig, axs = plt.subplots(2, 2, figsize=(13, 13))
    lay.draw_face1(axs[0, 0])
    lay.draw_ring(axs[0, 1])
    lay.draw_face2(axs[1, 0], states=(1, 0, 0, 0), turret_deg=0.0)
    lay.draw_face2(axs[1, 1], states=(1, 0, 0, 0), turret_deg=90.0, knock=True)
    axs[1, 1].set_title("面2：ターレットを90°に回してノック（押し棒が最も出た瞬間）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "section_faces.png", dpi=130)
    plt.close(fig)
    fig, axs = plt.subplots(2, 1, figsize=(14, 9))
    lay.draw_side(axs[0], 0)
    lay.draw_side(axs[1], 45)
    fig.tight_layout()
    fig.savefig(OUT / "section_side.png", dpi=130)
    plt.close(fig)

    # ================================================================ 3. Geneva (needed by 2 and 7)
    G = Geneva.from_config(wr["geneva"])
    d1, d2 = G.ratios()
    gen_rows = []
    for Rc in (wr["geneva"]["lock_concave_radius"], wr["geneva"]["lock_concave_radius_alt"]):
        g = Geneva.from_config(wr["geneva"], Rc)
        play = g.lock_play()
        need, frac, tol = g.relief()
        gen_rows.append(dict(concave_radius=Rc, gap=Rc - g.r_lock, play_deg=math.degrees(play),
                             rod_tip_error_mm=wr["push_rod"]["tip_rest"] * play,
                             button_error_mm=mod["latch"]["button_off"] * play,
                             relief_half_deg=math.degrees(need), locked_fraction=frac,
                             rest_tolerance_deg=math.degrees(tol)))
    write_csv("geneva.csv", gen_rows)
    # drift of the driver's rest angle: motor counts 360 deg, the one-way loses some, the ratchet catches
    pitch_r = 360.0 / wr["ratchet"]["teeth"]
    eps = parts["one_way"]["lost_motion_deg"] + 1.0            # + G1/G2 backlash (estimate 1 deg)
    drift = {}
    for name, extra in (("count_360", 0.0), ("overshoot_eps+3", eps + 3.0)):
        phi = 0.0
        hist = []
        for _ in range(20):
            phi += 360.0 - eps + extra                          # forward 1 turn
            phi = pitch_r * math.floor(phi / pitch_r + 1e-9)    # reverse: drag pulls back to the pawl
            hist.append(phi - 360.0 * len(hist) - 360.0)
        drift[name] = hist
    tol0 = gen_rows[0]["rest_tolerance_deg"]
    n_fail = next((i + 1 for i, h in enumerate(drift["count_360"]) if abs(h) > tol0), None)
    est["geneva"] = dict(a=G.a, b=G.b, slot_inner=G.slot_inner, slot_bottom=G.slot_bottom,
                         max_speed_ratio=d1, max_accel_ratio=d2, index_fraction=0.25,
                         rows=gen_rows, drift_per_cycle_deg=drift["count_360"][0],
                         cycles_until_unlock=n_fail,
                         drift_with_overshoot_after20=drift["overshoot_eps+3"][-1])

    # ================================================================ 2. writer forces
    latch = LatchTrain.from_config(mod)
    rod = wr["push_rod"]
    det_T, det_ang = detent_torque(wr["detent"])
    ow = parts["one_way"]
    wm = GearMotor.from_config(parts["writer_motor"])
    T_lim = wm.torque_at_current(wr["timing"]["current_limit_A"])
    SF = wr["timing"]["safety_factor_torque"]
    eta_cam = wr["cam"]["efficiency"]
    designs = {
        "spec": dict(cam=Cam.from_config(wr["cam"], lift=wr["cam"]["lift"], r_base=wr["cam"]["base_radius_spec"]), k_tip=0.0),
        "proposed": dict(cam=Cam.from_config(wr["cam"], lift=wr["cam"]["lift_proposed"]), k_tip=rod["tip_spring_k"]),
    }
    knock_rows = []
    profiles = {}
    for dname, D in designs.items():
        for start_on, ttt, off in itertools.product([False, True], [False, True],
                                                     [-rod["tolerance"], 0.0, rod["tolerance"]]):
            pr = knock_profile(D["cam"], rod, latch, start_on, ttt, eta_cam, det_T, det_ang,
                               ow["drag_torque"], off, D["k_tip"])
            ok_reach = pr["reaches"] >= latch.b_needed
            Tpk = float(np.max(pr["T"]))
            knock_rows.append(dict(design=dname, start="ON" if start_on else "OFF",
                                   tip_to_tip=ttt, rod_offset_mm=off, button_reaches=pr["reaches"],
                                   switches=ok_reach, stalls=not math.isfinite(Tpk),
                                   F_rod_max=float(np.max(pr["F"][np.isfinite(pr["F"])])),
                                   T_peak_mNm=Tpk * 1e3, min_eta_guide=float(np.min(pr["eta_guide"])),
                                   jam=pr["jam"]))
            if off == 0.0 and not ttt:
                profiles[(dname, start_on)] = pr
    write_csv("knock.csv", knock_rows)
    prop = [r for r in knock_rows if r["design"] == "proposed"]
    T_knock_max = max(r["T_peak_mNm"] for r in prop) * 1e-3
    F_knock_max = max(r["F_rod_max"] for r in prop)
    spec_rows = [r for r in knock_rows if r["design"] == "spec"]
    # forward torque (indexing): one-way B drag + ratchet + turret through the Geneva
    tw = wr["turret"]
    w_drv = wm.w0                                                # driver turns with the motor (1:1)
    T_fwd_index = (tw["friction_torque"] + tw["J"] * w_drv**2 * d2) * d1 / 0.9
    T_fwd_peak = ow["drag_torque"] + wr["ratchet"]["pawl_drag_torque"] + T_fwd_index
    th = np.linspace(0, 2 * math.pi, 3601, endpoint=False)
    in_index = np.abs(np.mod(th, 2 * math.pi) - math.pi) <= math.pi / 4
    T_fwd = ow["drag_torque"] + wr["ratchet"]["pawl_drag_torque"] + np.where(in_index, T_fwd_index, 0)
    t_fwd_rev = wm.rev_time(th, T_fwd)
    pr_nom = profiles[("proposed", False)]
    t_knock = wm.rev_time(pr_nom["theta"], pr_nom["T"])
    # detent window
    det_lo = wr["detent"]["safety_factor"] * ow["drag_torque"]
    det_hi = min(T_lim, ow["Md"]) / SF - ow["drag_torque"]
    est["writer"] = dict(
        bellcrank_ratio=latch.ratio, sleeve_travel=latch.s_travel, return_margin_N=latch.return_margin(),
        F_rod_max_N=F_knock_max, T_knock_peak_mNm=T_knock_max * 1e3, T_forward_peak_mNm=T_fwd_peak * 1e3,
        motor_stall_mNm=wm.Ts * 1e3, motor_T_at_limit_mNm=T_lim * 1e3,
        current_limit_A=wr["timing"]["current_limit_A"], oneway_Md_mNm=ow["Md"] * 1e3,
        margin_knock_vs_limit=T_lim / T_knock_max, margin_knock_vs_oneway=ow["Md"] / T_knock_max,
        detent_T_mNm=det_T * 1e3, detent_window_mNm=[det_lo * 1e3, det_hi * 1e3],
        detent_ok=det_lo <= det_T <= det_hi,
        detent_overlaps_rise=det_ang > designs["proposed"]["cam"].dwell,
        t_forward_rev_s=t_fwd_rev, t_knock_rev_s=t_knock,
        spec_design_switch_rate=sum(r["switches"] and not r["stalls"] for r in spec_rows) / len(spec_rows),
        spec_design_stalls=sum(r["stalls"] for r in spec_rows),
        proposed_switch_rate=sum(r["switches"] and not r["stalls"] for r in prop) / len(prop),
        max_pressure_angle_deg=float(np.degrees(np.max(designs["proposed"]["cam"].pressure_angle(th)))),
        guide_jam=any(r["jam"] for r in knock_rows),
        min_guide_eta=min(r["min_eta_guide"] for r in prop))
    # plot: knock profile
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for (dname, son), pr in profiles.items():
        lab = f"{'仕様' if dname == 'spec' else '提案'}・{'ON→OFF' if son else 'OFF→ON'}"
        deg = np.degrees(pr["theta"])
        ax[0].plot(deg, pr["xb"], label=lab)
        ax[1].plot(deg, pr["F"], label=lab)
        ax[2].plot(deg, np.where(np.isfinite(pr["T"]), pr["T"] * 1e3, np.nan), label=lab)
    ax[0].axhline(latch.b_needed, color="k", ls=":", lw=0.8); ax[0].axhline(latch.b_bottom, color="r", ls=":", lw=0.8)
    ax[0].set_ylabel("ボタンの位置 [mm]"); ax[1].set_ylabel("押し棒の力 [N]")
    ax[2].axhline(T_lim * 1e3, color="r", ls="--", lw=0.8, label="電流制限でのトルク")
    ax[2].set_ylabel("カム軸のトルク [mN·m]"); ax[2].set_xlabel("カムの角度（逆転） [deg]")
    ax[2].legend(fontsize=7); ax[0].legend(fontsize=7)
    ax[0].set_title("ノック1回転：ボタン位置・押し棒の力・トルク（公差0、爪の山当たりなし）")
    fig.tight_layout(); fig.savefig(OUT / "knock.png", dpi=120); plt.close(fig)

    # ================================================================ 4. one-way clutches
    T_A = T_fwd_peak
    ow_rows = [dict(position="A（G1の中、層2）", carries="正転：ターレットの割り出し", T_req_mNm=T_A * 1e3,
                    Md_mNm=ow["Md"] * 1e3, margin=ow["Md"] / T_A),
               dict(position="B（カムの中、面2）", carries="逆転：ノック（戻り止めを含む）", T_req_mNm=T_knock_max * 1e3,
                    Md_mNm=ow["Md"] * 1e3, margin=ow["Md"] / T_knock_max),
               dict(position="B（拘束時）", carries="押し棒が詰まったとき：電流制限のトルク", T_req_mNm=T_lim * 1e3,
                    Md_mNm=ow["Md"] * 1e3, margin=ow["Md"] / T_lim),
               dict(position="B（電流制限なしで拘束）", carries="モーターの拘束トルク", T_req_mNm=wm.Ts * 1e3,
                    Md_mNm=ow["Md"] * 1e3, margin=ow["Md"] / wm.Ts)]
    write_csv("oneway.csv", ow_rows)
    est["oneway"] = ow_rows

    dc, bc, dr = mod["dog_clutch"], mod["bellcrank"], mod["drum"]
    r_d, r_j = dr["radius"] * 1e-3, finger.r[0]
    T_tip = finger.max_tensions(finger.F_tip)                    # per tendon, worst posture, 2 N
    T_grav = finger.max_tensions(0.0)
    w_joint = math.radians(drv["targets"]["joint_speed_deg_s"])
    w_drum = w_joint * r_j / r_d
    # ================================================================ 6. drive performance
    mot = DCMotor.from_config(parts["power_motor"])
    eta = drv["reduction"]["efficiency"]
    V = cfg["parts"]["supply"]["V_max"]
    I_lim = parts["power_driver"]["I_peak_allowed"]
    N2 = dr["post_reduction"]
    Jq = joint_inertias(finger)
    J_ring_drum = rg["J"] * (N2 * rings["r_small"] / rings["r_ring"]) ** 2
    J_fixed = J_ring_drum + 4 * 2e-7 * N2**2                     # ring + 4 input/clutch sets (2e-7 each, estimate)
    fr = drv["friction"]["tendon_torque_per_joint"] + dr["bearing_torque"]

    def load_and_J(on):
        J = J_fixed + sum(dr["J"] + Jq[i] * (r_d / r_j) ** 2 for i in on)
        T = sum(T_grav[i] * r_d + fr for i in on)
        return J, T

    def recip(N, on, amp_deg, cont=False):
        J, T = load_and_J(on)
        th = math.radians(amp_deg) * r_j / r_d
        f = fastest_continuous if cont else rest_to_rest
        mv = f(mot, N, eta, J, T, th, V, I_lim, math.inf)
        return mv

    def joint_speed(N, on):
        _, T = load_and_J(on)
        i = T / (N * eta) / mot.Kt + mot.I0
        w_m = (drv["reduction"]["V_headroom"] * V - i * mot.R) / mot.Ke
        return math.degrees(w_m / N * r_d / r_j)

    scan = []
    all4 = [0, 1, 2, 3]
    for N in drv["reduction"]["N_scan"]:
        row = dict(N=N, joint_speed_deg_s=joint_speed(N, all4))
        for amp in (30, 90):
            mv = recip(N, all4, amp, cont=True)
            row[f"f_cont_{amp}_Hz"] = 1 / (2 * mv.t) if mv.ok else 0.0
        T_hold = float(np.sum(T_tip)) * r_d / (N * eta)
        row["I_hold_all_2N_A"] = T_hold / mot.Kt + mot.I0
        scan.append(row)
    write_csv("reduction_scan.csv", scan)
    N_sel = drv["reduction"]["N_total"]
    if N_sel is None:
        ok = []
        for r in scan:
            if r["joint_speed_deg_s"] < drv["targets"]["joint_speed_deg_s"]:
                continue
            if all(1 / (2 * recip(r["N"], all4, amp, cont=True).t) >= f for amp, f in drv["targets"]["reciprocation"]):
                ok.append(r["N"])
        N_sel = max(ok) if ok else max(scan, key=lambda r: r["f_cont_30_Hz"])["N"]
    rec_rows = []
    for label, on in (("1関節（MCP）", [1]), ("4関節すべて", all4)):
        for amp, f_target in drv["targets"]["reciprocation"]:
            mv = recip(N_sel, on, amp)
            mc = recip(N_sel, on, amp, cont=True)
            rec_rows.append(dict(case=label, amplitude_deg=amp, target_Hz=f_target,
                                 f_max_Hz=1 / (2 * mv.t), period_max_s=2 * mv.t, I_rms_max_A=mv.i_rms,
                                 I_peak_A=mv.i_peak,
                                 f_cont_Hz=1 / (2 * mc.t) if mc.ok else 0.0,
                                 period_cont_s=2 * mc.t if mc.ok else math.inf,
                                 meets_target_cont=mc.ok and 1 / (2 * mc.t) >= f_target,
                                 burst_s_at_max=mot.burst_time(mv.i_rms)))
    write_csv("reciprocation.csv", rec_rows)
    # fingertip 2 N
    tip_rows = []
    names = finger.names
    for i, nm in enumerate(names):
        T_m = T_tip[i] * r_d / (N_sel * eta)
        tip_rows.append(dict(case=f"{nm} だけ（指先2N）", tension_N=T_tip[i], drum_Nm=T_tip[i] * r_d,
                             I_hold_A=T_m / mot.Kt + mot.I0,
                             V_at_400dps=mot.steady(T_m, w_drum * N_sel)[1]))
    T_m = float(np.sum(T_tip)) * r_d / (N_sel * eta)
    tip_rows.append(dict(case="4関節が同時に最悪（上限の見積もり）", tension_N=float(np.sum(T_tip)),
                         drum_Nm=float(np.sum(T_tip)) * r_d, I_hold_A=T_m / mot.Kt + mot.I0,
                         V_at_400dps=mot.steady(T_m, w_drum * N_sel)[1]))
    write_csv("fingertip_2N.csv", tip_rows)
    # tendon stretch
    td = parts["tendon"]
    k_side = td["E_eff"] * math.pi * (td["diameter"] / 2) ** 2 / td["length_per_side"]
    stretch_deg = np.degrees(T_tip / (2 * k_side) / r_j)          # both sides preloaded
    est["drive"] = dict(N_total=N_sel, N1=N_sel / N2, N2=N2, motor=mot.name,
                        joint_speed_deg_s=joint_speed(N_sel, all4),
                        joint_speed_1_deg_s=joint_speed(N_sel, [1]),
                        reciprocation=rec_rows, fingertip=tip_rows,
                        tendon_k_side_N_per_m=k_side, tendon_stretch_deg_2N=stretch_deg.tolist(),
                        J_rotor_at_drum=mot.J * N_sel**2, J_load_at_drum_all4=load_and_J(all4)[0])
    fig, ax = plt.subplots(figsize=(7, 4))
    for label in ("1関節（MCP）", "4関節すべて"):
        rr = [r for r in rec_rows if r["case"] == label]
        ax.plot([r["amplitude_deg"] for r in rr], [r["f_max_Hz"] for r in rr], "o-", label=f"{label}：最速（20 A）")
        ax.plot([r["amplitude_deg"] for r in rr], [r["f_cont_Hz"] for r in rr], "s--", label=f"{label}：連続")
    ax.plot([a for a, _ in drv["targets"]["reciprocation"]], [f for _, f in drv["targets"]["reciprocation"]],
            "k*", ms=10, label="目安")
    ax.set_xlabel("振れ幅 [deg]"); ax.set_ylabel("往復の周波数 [Hz]"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    ax.set_title(f"往復（動力モーターの正転・逆転のみ）N = {N_sel}")
    fig.tight_layout(); fig.savefig(OUT / "reciprocation.png", dpi=120); plt.close(fig)

    # start of motion from rest (for the dog clutch delay): full current, speed capped at the target
    J4 = mot.J * N_sel**2 + load_and_J(all4)[0]
    alpha_drum = (mot.Kt * (I_lim - mot.I0) * N_sel * eta - load_and_J(all4)[1]) / J4

    def start_delay(angle_drum):
        """Time for the drum side to turn angle_drum from rest (accelerate, then w_drum)."""
        t_acc = w_drum / alpha_drum
        th_acc = 0.5 * alpha_drum * t_acc**2
        if angle_drum <= th_acc:
            return math.sqrt(2 * angle_drum / alpha_drum)
        return t_acc + (angle_drum - th_acc) / w_drum

    # ================================================================ 5. dog clutch
    dog_rows = []
    for N2, teeth in itertools.product(dr["post_reduction_scan"], dc["teeth_scan"]):
        res = dog_engagement(teeth, N2, dc, bc, r_d, r_j, w_drum, float(np.max(T_tip)) * r_d,
                             float(np.max(T_grav)) * r_d, 0.95 if N2 > 1 else 1.0)
        row = res.__dict__
        ang = math.radians(row["free_max_deg"]) / N2                 # at the drum
        row["t_delay_start_ms"] = start_delay(ang) * 1e3
        row["t_delay_start_mean_ms"] = (1 - row["p_immediate"]) * start_delay(ang / 2) * 1e3
        dog_rows.append(row)
    write_csv("dog_clutch.csv", dog_rows)
    base = next(r for r in dog_rows if r["N2"] == dr["post_reduction"] and r["teeth"] == dc["teeth"])
    alt = next(r for r in dog_rows if r["N2"] == 4 and r["teeth"] == dc["teeth"])
    # gear stresses at 2 N (all joints at their worst at once: conservative)
    gear_rows = []
    fw = rg["face_width"]
    for N2 in dr["post_reduction_scan"]:
        T_in = T_tip * r_d / (N2 * (0.95 if N2 > 1 else 1.0))
        F_in = T_in / (rings["r_small"] * 1e-3)
        F_pin = float(np.sum(F_in))
        s_in = float(np.max(F_in)) / (fw * rings["m"] * lewis_Y(rings["z_small"]))
        s_pin = F_pin / (fw * rings["m"] * lewis_Y(rings["z_small"]))
        s_ring = F_pin / (fw * rings["m"] * lewis_Y(rings["z_ring"], internal=True))
        gear_rows.append(dict(N2=N2, F_input_max_N=float(np.max(F_in)), F_pinion_N=F_pin,
                              sigma_input_MPa=s_in, sigma_pinion_MPa=s_pin, sigma_ring_MPa=s_ring,
                              allowable_MPa=rg["allowable_stress"],
                              printed_ok=max(s_in, s_pin, s_ring) <= rg["allowable_stress"]))
    write_csv("gear_stress.csv", gear_rows)
    est["dog"] = dict(base=base, alt_N2_4=alt, gears=gear_rows,
                      tensions_tip2N=T_tip.tolist(), tensions_gravity=T_grav.tolist())

    # ================================================================ 7. write times
    tm = wr["timing"]
    seq = lambda steps: sequence_time(steps, t_fwd_rev, t_knock, tm["settle_s"], tm["reverse_s"])
    jog_ms = base["t_delay_start_ms"]
    pat_rows = []

    def pattern(name, cases):
        ts, nf, nk = [], [], []
        for turret, s, t in cases:
            steps, _ = plan(turret, s, t)
            ts.append(seq(steps))
            nf.append(sum(k for kind, k in steps if kind == "F"))
            nk.append(sum(1 for kind, _ in steps if kind == "K"))
        pat_rows.append(dict(pattern=name, mean_s=float(np.mean(ts)), max_s=float(np.max(ts)),
                             mean_forward_turns=float(np.mean(nf)), knocks=float(np.mean(nk)),
                             plus_engage_jog_max_s=float(np.max(ts)) + jog_ms / 1e3))

    Z = (0, 0, 0, 0)
    pattern("目の前の1関節を切り替え", [(0, Z, (1, 0, 0, 0))])
    pattern("1関節をON（全部OFFから、ターレットの向きはどこでも）",
            [(p, Z, t) for p in range(4) for t in all_states() if sum(t) == 1])
    pattern("2関節をON（全部OFFから）", [(p, Z, t) for p in range(4) for t in all_states() if sum(t) == 2])
    pattern("4関節すべてON（全部OFFから）", [(p, Z, (1, 1, 1, 1)) for p in range(4)])
    pattern("ONの1関節をOFFにして別の1関節をON",
            [(p, s, t) for p in range(4) for s in all_states() for t in all_states()
             if sum(s) == 1 and sum(t) == 1 and s != t])
    pattern("どの状態からどの状態へも（平均と最悪）",
            [(p, s, t) for p in range(4) for s in all_states() for t in all_states()])
    write_csv("write_times.csv", pat_rows)
    est["write"] = dict(t_forward_rev_s=t_fwd_rev, t_knock_s=t_knock, jog_ms=jog_ms, patterns=pat_rows)

    # ================================================================ 8. BOM and cost
    P = parts
    fil = P["filament"]["price_jpy_per_g"]
    printed_g_finger, printed_g_shared = 140.0, 40.0             # 推定：モジュール4個・書き込み係・ドラム・指 / 前腕のケースの一部と動力の減速
    per_finger = [  # (item, qty per finger, unit price, kind)
        ("書き込みモーター " + P["writer_motor"]["model"], 1, P["writer_motor"]["price_jpy"], "電気"),
        ("書き込みモーターのドライバ " + P["writer_driver"]["model"], 1, P["writer_driver"]["price_jpy"], "電気"),
        ("ワンウェイベアリング " + P["one_way"]["model"], 2, P["one_way"]["price_jpy"], "機械"),
        ("ドラム軸の磁気エンコーダ " + P["encoder"]["model"], 4, P["encoder"]["price_jpy"], "電気"),
        ("駆動車の基準センサー（提案） " + P["index_sensor"]["model"], 1, P["index_sensor"]["price_jpy"], "電気"),
        ("軸受 " + P["bearing_small"]["model"], 30, P["bearing_small"]["price_jpy"], "機械"),
        ("焼入れ軸ほか（中心軸、駆動軸、入力軸×4、ドラム軸×4）", 10, P["shaft_center"]["price_jpy"], "機械"),
        ("ばね（ラッチ4、フォーク8、戻り止め、押し棒2、爪）", 16, 50, "機械"),
        ("玉、M2ねじ、スリーブ、ピンなど", 1, 400, "機械"),
        ("腱 " + P["tendon"]["model"], 1, P["tendon"]["price_jpy"], "機械"),
        ("3Dプリント部品（PETG、推定 %.0f g）" % printed_g_finger, 1, printed_g_finger * fil, "印刷"),
    ]
    shared = [
        ("動力モーター " + P["power_motor"]["model"], 1, P["power_motor"]["price_jpy"], "電気"),
        ("動力の遊星ギアヘッド " + P["power_gearhead"]["model"], 1, P["power_gearhead"]["price_jpy"], "機械"),
        ("動力のドライバ " + P["power_driver"]["model"], 1, P["power_driver"]["price_jpy"], "電気"),
        ("リング（ピニオン軸）の回転センサー " + P["ring_sensor"]["model"], 1, P["ring_sensor"]["price_jpy"], "電気"),
        ("I2C マルチプレクサ " + P["i2c_mux"]["model"], 1, P["i2c_mux"]["price_jpy"], "電気"),
        ("マイコン " + P["controller"]["model"], 1, P["controller"]["price_jpy"], "電気"),
        ("3Dプリント部品（受け渡し歯車、ケースの一部、推定 %.0f g）" % printed_g_shared, 1, printed_g_shared * fil, "印刷"),
    ]
    bom = []
    for item, q, u, kind in per_finger:
        bom.append(dict(item=item, kind=kind, qty_1finger=q, qty_5fingers=5 * q, unit_jpy=u))
    for item, q, u, kind in shared:
        q5 = 3 if "マルチプレクサ" in item else q                  # 20 encoders -> 3 x 8 ch
        bom.append(dict(item=item, kind=kind, qty_1finger=q, qty_5fingers=q5, unit_jpy=u))
    for r in bom:
        r["cost_1finger"] = r["qty_1finger"] * r["unit_jpy"]
        r["cost_5fingers"] = r["qty_5fingers"] * r["unit_jpy"]
    cs = P["conventional_servo"]
    conv = lambda n: n * cs["price_jpy"] + 600 * math.ceil(n / 16) + P["controller"]["price_jpy"] + 1500  # PCA9685, 5 V 電源
    write_csv("bom.csv", bom)
    est["bom"] = dict(cost_1finger=sum(r["cost_1finger"] for r in bom),
                      cost_5fingers=sum(r["cost_5fingers"] for r in bom),
                      conventional_1finger=conv(4), conventional_5fingers=conv(20),
                      electrical_1=sum(r["qty_1finger"] for r in bom if r["kind"] == "電気"),
                      electrical_5=sum(r["qty_5fingers"] for r in bom if r["kind"] == "電気"),
                      mass_1finger_g=(P["power_motor"]["mass"] + P["power_gearhead"]["mass"] + P["writer_motor"]["mass"]) * 1e3
                      + printed_g_finger + printed_g_shared + 60,
                      length_5fingers_mm=stack[i_wm]["z0"] + 5 * (revolver_len + fa["gap_between_layers"]),
                      forearm_reference_mm=fa["forearm_length_reference"])

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (bool, np.bool_)):
            return bool(o)
        if isinstance(o, (float, np.floating)):
            return None if not math.isfinite(o) else round(float(o), 5)
        if isinstance(o, np.integer):
            return int(o)
        return o

    with open(OUT / "estimates.json", "w") as f:
        json.dump(clean(est), f, ensure_ascii=False, indent=1)
    return est


if __name__ == "__main__":
    e = main()
    print(json.dumps({k: e[k] for k in ("fit", "writer", "geneva")}, ensure_ascii=False, indent=1, default=str)[:6000])
