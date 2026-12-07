"""Checkpoint 1: feasibility estimates (spec ch. 5) and mechanism comparisons.

Usage: python -m analysis.checkpoint1  -> results/checkpoint1/{estimates.json, *.csv, *.png}
Every number comes from config/*.yaml; change a value and re-run.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib

import numpy as np

from fmf.finger import Finger, eyelet_length_change
from fmf.motor import DCMotor, fastest_continuous, general_actuator_params, rest_to_rest
from fmf.params import RESULTS_DIR, load_config, rpm, screw_efficiency, screw_torques
from fmf.transmission import make_outputs

OUT = RESULTS_DIR / "checkpoint1"
DEG = math.pi / 180


def write_csv(name, rows):
    with open(OUT / name, "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def rnd(x, n=4):
    if isinstance(x, dict):
        return {k: rnd(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.{n}g}") if math.isfinite(x) else str(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return rnd(x.tolist(), n)
    return x


class Setup:
    def __init__(self, cfg=None):
        self.cfg = c = cfg or load_config()
        self.mot = DCMotor.from_config(c["parts"]["motor"])
        self.fing = Finger.from_config(c["finger"])
        dr = c["drive"]
        self.w_shaft = rpm(dr["shaft_rpm"])
        self.w_joint_target = dr["targets"]["joint_speed_deg_s"] * DEG
        self.outputs = make_outputs(c, self.fing.r[1], self.w_shaft, self.w_joint_target)
        self.out = self.outputs[c["output"]["selected"]]
        gb = c["gearbox"]
        self.gb = gb["options"][gb["selected"]]
        self.eta_gb = gb["mesh_efficiency"] ** self.gb["meshes_fwd"]
        self.eta_red = dr["reduction"]["efficiency"]
        self.V = c["parts"]["supply"]["V_max"]
        self.I_peak = c["parts"]["driver"]["I_peak_allowed"]
        self.fp = gb["fall_prevention"]["options"][gb["fall_prevention"]["selected"]]
        self.n_hand = sum(f["joints"] for f in c["hand"]["fingers"])

    def J_shaft(self, n_gb):
        s = self.cfg["drive"]["shaft"]
        return s["J_extra"] + n_gb * s["J_per_gearbox"]

    def shaft_torque_per_joint(self, T, ratio=1.0, out=None):
        """Shaft torque to pull net tension T through one joint at stage `ratio`."""
        o = out or self.out
        drag = self.fp.get("drag_torque", 0.0)
        return ratio * (T * o.T_per_tension + drag) / self.eta_gb

    def load_torque(self, tensions, out=None):
        b = self.cfg["drive"]["shaft"]["bearing_torque"]
        return b + sum(self.shaft_torque_per_joint(T, 1.0, out) for T in tensions)


# ---------------------------------------------------------------- 1. speed
def joint_speeds(S):
    rows = []
    for k, o in S.outputs.items():
        w = o.g * S.w_shaft * o.shaft_scale
        rows.append(dict(option=k, name=o.name, g=o.g, shaft_rpm=S.cfg["drive"]["shaft_rpm"] * o.shaft_scale,
                         joint_deg_s=w / DEG, t90_s=(90 * DEG) / w, reduction_after_gearbox=o.reduction))
    return rows


# ---------------------------------------------------------------- 2. finger
def finger_statics(S):
    f = S.fing
    Tmax = f.max_tensions()
    Tgrav = f.max_tensions(tip_force=0.0)
    trav = f.drive_travel()
    a = f.q_range[0, 1]
    dL = eyelet_length_change(a, f.delta_abd)
    return dict(joints=f.names, max_tension_tip2N=Tmax, max_tension_gravity=Tgrav,
                drive_travel_mm=(trav * 1e3), stroke_mm=(trav[:, 1] - trav[:, 0]) * 1e3,
                coupling_flex=f.r_pass / f.r[1],
                coupling_abd_worst=f.delta_abd / f.r[1],
                abd_loop_length_change_mm=2 * abs(dL) * 1e3,
                abd_strand_length_change_mm=abs(dL) * 1e3)


# ---------------------------------------------------------------- 3. torque, power, motor point
def torque_power(S, N):
    f = S.fing
    T = f.T_design
    rows = []
    for k, o in S.outputs.items():
        per_joint = S.shaft_torque_per_joint(T, 1.0, o)
        w = S.w_shaft * o.shaft_scale
        for label, n in (("finger", f.n), ("hand_15", 15), ("hand", S.n_hand), ("hand_thumb5", S.n_hand + 1)):
            Ts = S.cfg["drive"]["shaft"]["bearing_torque"] + n * per_joint
            Nk = N / o.shaft_scale
            i, V = S.mot.steady(Ts / (Nk * S.eta_red), w * Nk)
            rows.append(dict(option=k, case=label, joints=n, shaft_torque=Ts, shaft_rpm=w * 60 / (2 * math.pi),
                             shaft_power=Ts * w, tendon_power=n * T * o.g * w * f.r[1],
                             motor_current=i, motor_voltage=V, motor_power_in=i * V,
                             within_voltage=V <= S.V * S.cfg["drive"]["reduction"]["V_headroom"],
                             within_I_cont=i <= S.mot.I_cont, burst_s=S.mot.burst_time(i)))
    return rows


# ---------------------------------------------------------------- 4. reduction ratio and reciprocation
def recip_load(S, n_joints):
    """Free-air reciprocation: gravity tensions only, all joints engaged at 1x (worst)."""
    Tg = S.fing.max_tensions(tip_force=0.0)
    ts = list(np.resize(Tg, n_joints))
    return S.load_torque(ts)


def half_cycle(S, N, A_joint, n_joints, continuous):
    th = A_joint / S.out.g
    Jsh = S.J_shaft(n_joints)
    TL = recip_load(S, n_joints)
    fn = fastest_continuous if continuous else rest_to_rest
    return fn(S.mot, N, S.eta_red, Jsh, TL, th, S.V, S.I_peak, S.w_shaft)


def scan_reduction(S):
    rows = []
    T = S.fing.T_design
    targets = S.cfg["drive"]["targets"]["reciprocation"]
    for N in S.cfg["drive"]["reduction"]["N_scan"]:
        Ts = S.load_torque([T] * S.n_hand)
        i, V = S.mot.steady(Ts / (N * S.eta_red), S.w_shaft * N)
        # steady_ok: the speed loop still has voltage headroom at the worst steady load.
        # Heating at that load is reported separately (burst time), since all joints
        # pulling 20 N at once is the worst case, not the normal duty.
        row = dict(N=N, hand_full_load_I=i, hand_full_load_V=V,
                   steady_ok=bool(V <= S.V * S.cfg["drive"]["reduction"]["V_headroom"]),
                   hand_full_load_burst_s=S.mot.burst_time(i))
        worst = math.inf
        for A, f_t in targets:
            mv = half_cycle(S, N, A * DEG, S.n_hand, continuous=False)
            mc = half_cycle(S, N, A * DEG, S.n_hand, continuous=True)
            row[f"f{A}_peak"] = 1 / (2 * mv.t) if mv.ok else 0.0
            row[f"f{A}_cont"] = 1 / (2 * mc.t) if mc.ok else 0.0
            worst = min(worst, row[f"f{A}_cont"] / f_t)
        row["cont_over_target_worst"] = worst
        rows.append(row)
    return rows


def choose_N(S, rows):
    fixed = S.cfg["drive"]["reduction"]["ratio"]
    if fixed:
        return fixed
    t_min = S.cfg["drive"]["reduction"]["full_load_burst_min_s"]
    ok = [r for r in rows if r["steady_ok"] and r["hand_full_load_burst_s"] >= t_min]
    return max(ok, key=lambda r: r["cont_over_target_worst"])["N"]


def reciprocation(S, N):
    rows = []
    for case, nj in (("finger", S.fing.n), ("hand", S.n_hand)):
        for A in range(10, 91, 10):
            mv = half_cycle(S, N, A * DEG, nj, False)
            mc = half_cycle(S, N, A * DEG, nj, True)
            rows.append(dict(case=case, amp_deg=A, f_peak=1 / (2 * mv.t), I_rms_peak=mv.i_rms,
                             I_peak=mv.i_peak, burst_s=S.mot.burst_time(mv.i_rms),
                             joint_peak_deg_s=mv.w_peak * S.out.g / DEG,
                             f_cont=1 / (2 * mc.t) if mc.ok else 0.0))
    targets = []
    for A, f_t in S.cfg["drive"]["targets"]["reciprocation"]:
        for case, nj in (("finger", S.fing.n), ("hand", S.n_hand)):
            # time-optimal at the target period would be the fastest; at the target frequency
            # find the smallest current limit that still makes it, and report RMS / burst time
            th = A * DEG / S.out.g
            t_need = 1 / (2 * f_t)
            lo, hi = 0.0, S.I_peak
            best = None
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                mv = rest_to_rest(S.mot, N, S.eta_red, S.J_shaft(nj), recip_load(S, nj), th, S.V, mid, S.w_shaft)
                if mv.ok and mv.t <= t_need:
                    best, hi = mv, mid
                else:
                    lo = mid
            targets.append(dict(case=case, amp_deg=A, f_target=f_t, reachable=best is not None,
                                I_limit_needed=hi if best else math.nan,
                                I_rms=best.i_rms if best else math.nan,
                                continuous=bool(best and best.i_rms <= S.mot.I_cont),
                                burst_s=S.mot.burst_time(best.i_rms) if best else 0.0))
    return rows, targets


def sensitivity_J(S, N):
    rows = []
    for k in (0.5, 1.0, 1.5):
        mot = S.mot
        J0 = mot.J
        mot.J = J0 * k
        r = {"J_rotor_factor": k}
        for A, _ in S.cfg["drive"]["targets"]["reciprocation"]:
            mv = half_cycle(S, N, A * DEG, S.n_hand, False)
            mc = half_cycle(S, N, A * DEG, S.n_hand, True)
            r[f"f{A}_peak"] = 1 / (2 * mv.t)
            r[f"f{A}_cont"] = 1 / (2 * mc.t) if mc.ok else 0.0
        mot.J = J0
        rows.append(r)
    return rows


# ---------------------------------------------------------------- gearbox comparison
def dial_torque(S, shift_force):
    d = S.cfg["gearbox"]["shift_drum"]
    beta = d["groove_angle_deg"] * DEG
    phi = math.atan(d["mu"])
    return d["radius_mm"] * 1e-3 * shift_force * math.tan(beta + phi) + d["detent_torque"]


def gearbox_compare(S):
    c = S.cfg
    gb = c["gearbox"]
    w = c["writer"]
    servo = c["parts"]["servo"]
    rows = []
    T_out = S.fing.T_design * S.out.T_per_tension
    for k, o in gb["options"].items():
        Td = dial_torque(S, o["shift_force"])
        T_servo = Td * w["writer_teeth"] / w["dial_teeth"]
        r_last = gb["module"] * o["last_mesh_min_teeth"] / 2 * 1e-3
        Ft = T_out / r_last
        sigma = Ft / (gb["face_width_mm"] * 1e-3 * gb["module"] * 1e-3 * gb["lewis_Y"])
        bl_out = o["meshes_fwd"] * gb["mesh_backlash_mm"] * 1e-3 / r_last + o["clutch_play_deg"] * DEG
        L, W, H = o["size_mm"]
        rows.append(dict(option=k, name=o["name"], parts_printed=o["parts_printed"], parts_bought=o["parts_bought"],
                         parts_total=o["parts_printed"] + o["parts_bought"], size_mm=f"{L}x{W}x{H}",
                         volume_cm3=L * W * H / 1000, largest_gear_mm=gb["module"] * (o["largest_teeth"] + 2),
                         eta_fwd=gb["mesh_efficiency"] ** o["meshes_fwd"], eta_rev=gb["mesh_efficiency"] ** o["meshes_rev"],
                         backlash_joint_deg=bl_out * S.out.g / DEG, dial_torque=Td, servo_torque=T_servo,
                         servo_margin=servo["stall_torque"] / T_servo, p_block=o["p_block"],
                         shift_motions=o["shift_motions"], tooth_stress_MPa=sigma / 1e6,
                         stress_ok=sigma <= gb["sigma_allow"]))
    return rows


def gear_stress_by_output(S):
    gb = S.cfg["gearbox"]
    o = gb["options"][gb["selected"]]
    r_last = gb["module"] * o["last_mesh_min_teeth"] / 2 * 1e-3
    rows = []
    for k, out in S.outputs.items():
        T_out = S.fing.T_design * out.T_per_tension
        sigma = T_out / r_last / (gb["face_width_mm"] * 1e-3 * gb["module"] * 1e-3 * gb["lewis_Y"])
        # module needed to bring sigma to the allowable (sigma ~ 1/m^2 at fixed teeth count)
        m_need = gb["module"] * math.sqrt(max(sigma / gb["sigma_allow"], 1e-9))
        rows.append(dict(option=k, gearbox_output_torque=T_out, tooth_stress_MPa=sigma / 1e6,
                         module_needed=max(gb["module"], m_need), shaft_rpm=S.cfg["drive"]["shaft_rpm"] * out.shaft_scale))
    return rows


def output_compare(S, N):
    rows = []
    tp = {(r["option"], r["case"]): r for r in torque_power(S, N)}
    stress = {r["option"]: r for r in gear_stress_by_output(S)}
    for k, o in S.outputs.items():
        c = o.cfg
        lost = o.backlash_out_rad * o.go + o.nut_backlash_joint
        rows.append(dict(option=k, name=o.name, eta_output=o.eta, joint_deg_s=o.g * S.w_shaft * o.shaft_scale / DEG,
                         shaft_rpm=S.cfg["drive"]["shaft_rpm"] * o.shaft_scale,
                         hand_shaft_torque=tp[(k, "hand")]["shaft_torque"], hand_motor_power_in=tp[(k, "hand")]["motor_power_in"],
                         motor_reduction=N / o.shaft_scale, tooth_stress_MPa=stress[k]["tooth_stress_MPa"],
                         module_needed=stress[k]["module_needed"], joint_res_deg=360 / 4096 * o.go,
                         lost_motion_joint_deg=lost / DEG, parts_per_joint=c["parts_printed"] + c["parts_bought"],
                         length_mm=c["length_mm"]))
    return rows


# ---------------------------------------------------------------- fall prevention
def fall_compare(S):
    c = S.cfg
    gb = c["gearbox"]
    fp = gb["fall_prevention"]
    f = S.fing
    ls = c["parts"]["lead_screw"]
    half = ls["thread_half_angle_deg"] * DEG
    o = S.out
    w_out = S.w_shaft                    # gearbox output speed at the 1x stage
    # back-drive torque on the gearbox output from the load, and the inertia that falls
    # everything below is at the gearbox output (where the stage clutch and the fall
    # prevention sit); joint angle = g * (gearbox output angle) at any stage
    rs = ls["d_mean"] / 2 + 0.0005
    J_screw = 0.5 * (7850 * math.pi * rs**2 * 0.075) * rs**2 if o.kind == "screw" else 0.0
    J_out = J_screw + 1.0e-6
    pts = np.cumsum(f.lengths[1:]) - f.lengths[1:] * (1 - f.com_ratio[1:])
    J_finger = float(np.sum(f.masses[1:] * pts**2))       # about MCP, extended
    J_tot = J_out + J_finger * o.g**2
    t_gap = fp["gap_time"]
    cases = {"gravity": f.max_tensions(tip_force=0.0)[1], "tip2N": f.T_design}

    def drop(T):
        if o.kind == "screw":
            _, Tl = screw_torques(T, ls["lead"], ls["d_mean"], half, ls["mu"])
            Tbd = max(-Tl, 0.0)
        else:
            Tbd = T * o.cfg["drum_radius"] / o.reduction * o.eta
        q = 0.5 * Tbd / J_tot * t_gap**2 * o.g
        return min(q, f.q_range[1, 1]), Tbd

    rows = []
    for k, s in fp["options"].items():
        r = dict(option=k, name=s["name"], parts=s["parts"], write_extra_s=s["write_extra_s"])
        if k == "S0":
            r["drop_gravity_deg"] = drop(cases["gravity"])[0] / DEG
            r["drop_tip2N_deg"] = drop(cases["tip2N"])[0] / DEG
            r["loss_per_joint_W"] = 0.0
            r["note"] = f"output free for {t_gap*1e3:.0f} ms"
        elif k == "S1":
            Tb = s["drag_factor"] * drop(cases["tip2N"])[1]
            r.update(drop_gravity_deg=0.0, drop_tip2N_deg=0.0, loss_per_joint_W=Tb * w_out,
                     note=f"brake {Tb*1e3:.1f} mN·m; hand at 1x loses {S.n_hand*Tb*w_out:.1f} W")
        elif k == "S2":
            lead = s["lead"]
            self_lock = screw_torques(1.0, lead, ls["d_mean"], half, ls["mu"])[1] >= 0
            eta2 = screw_efficiency(lead, ls["d_mean"], half, ls["mu"])
            eta8 = screw_efficiency(ls["lead"], ls["d_mean"], half, ls["mu"])
            r.update(drop_gravity_deg=0.0 if self_lock else math.nan, drop_tip2N_deg=0.0 if self_lock else math.nan,
                     loss_per_joint_W=f.T_design * o.g * S.w_shaft * f.r[1] * (1 / eta2 - 1 / eta8),
                     note=f"self-locking={self_lock}, eta {eta2:.2f} vs {eta8:.2f}; shaft x{ls['lead']/lead:.0f} faster")
        elif k == "S3":
            q = 2 * math.pi / s["lock_teeth"] * o.g
            r.update(drop_gravity_deg=q / DEG, drop_tip2N_deg=q / DEG, loss_per_joint_W=0.0,
                     note="worst drop = one lock tooth (unless jogged to seat first)")
        elif k == "S4":
            r.update(drop_gravity_deg=0.0, drop_tip2N_deg=0.0, loss_per_joint_W=s["drag_torque"] * w_out,
                     note=f"lost motion {s['play_deg']*o.g:.2f} deg at the joint per reversal")
        rows.append(r)
    return rows


# ---------------------------------------------------------------- writer
def writer_times(S):
    c = S.cfg
    w = c["writer"]
    servo = c["parts"]["servo"]
    gbk = c["gearbox"]["selected"]
    gbo = c["gearbox"]["options"][gbk]
    omega = 60 / (servo["speed_s_per_60deg"] * w["servo_speed_factor"])     # deg/s
    settle = w["settle_s"]
    p = w["dial_pitch_mm"]
    tooth = 360 / w["writer_teeth"]
    engage = (w["writer_gap_teeth"] + 1) / 2

    def turn(k):
        if k == 0:
            return 0.0
        return 2 * (engage + k) * tooth / omega + 2 * settle

    max_steps = int(90 / tooth - engage)
    res = dict(servo_deg_s=omega, turn_1step_s=turn(1), turn_3steps_s=turn(3), turn_6steps_s=turn(6),
               max_steps_one_way=max_steps)
    layouts = {}
    for n_d, label in ((S.fing.n, "finger"), (S.n_hand, "hand")):
        # W2: two staggered rows, effective pitch p/2
        travel = (n_d - 1) * p / 2
        rng = w["servo1_range_deg"]
        r_pin = travel / (w["layouts"]["W2"]["step_up"] * rng * DEG) if travel else 0
        deg_per_mm = rng / travel if travel else 0
        err_mm = (1.0 / deg_per_mm) if travel else 0     # +-1 deg of servo1
        # W1: ring
        dphi = rng / max(n_d - 1, 1)
        R = p / (2 * math.sin(dphi * DEG / 2))
        layouts[label] = dict(W2_travel_mm=travel, W2_pinion_radius_mm=r_pin, W2_pos_error_mm=err_mm,
                              W1_ring_radius_mm=R, W1_ring_diameter_mm=2 * R + 40)

        def move_time(n_pitch, layout):
            if n_pitch == 0:
                return 0.0
            if layout == "W2":
                return n_pitch * (p / 2) * deg_per_mm / omega + settle
            return n_pitch * dphi / omega + settle

        jog = w["verify"]["jog_time_s"]
        retry = gbo["p_block"] * (jog + 0.1)
        extra = c["gearbox"]["fall_prevention"]["options"][c["gearbox"]["fall_prevention"]["selected"]]["write_extra_s"]
        for layout in ("W1", "W2"):
            # all dials, 3 steps each on average (worst 6), sweeping once from one end
            t_all = move_time(n_d - 1, layout) + n_d * (turn(3) + retry + extra) + jog
            t_all_worst = move_time(n_d - 1, layout) + n_d * (turn(6) + retry + extra) + jog
            # one dial, average distance n/3 from where the writer stands
            t_one = move_time(round(n_d / 3), layout) + turn(3) + retry + extra + jog
            layouts[label][f"{layout}_all_s"] = t_all
            layouts[label][f"{layout}_all_worst_s"] = t_all_worst
            layouts[label][f"{layout}_one_s"] = t_one
            if label == "hand":
                # one dial per finger (5), spread over the row
                layouts[label][f"{layout}_five_s"] = move_time(n_d - 1, layout) + 5 * (turn(3) + retry + extra) + jog
    res["layouts"] = layouts
    return res


# ---------------------------------------------------------------- resolution, backlash, stretch
def resolution(S, N):
    c = S.cfg
    gb = c["gearbox"]
    o = S.out
    bits = c["parts"]["encoder"]["bits"]
    res_out = 2 * math.pi / 2**bits
    g = S.gb
    r_last = gb["module"] * g["last_mesh_min_teeth"] / 2 * 1e-3
    bl_mesh = g["meshes_fwd"] * gb["mesh_backlash_mm"] * 1e-3 / r_last
    bl_clutch = g["clutch_play_deg"] * DEG
    bl_fp = S.fp.get("play_deg", 0.0) * DEG
    lost = (bl_mesh + bl_clutch + bl_fp) * o.g + o.backlash_out_rad * o.go + o.nut_backlash_joint
    t = c["parts"]["tendon"]
    k = t["E_eff"] * math.pi * (t["diameter"] / 2) ** 2 / t["length_per_side"]
    r = S.fing.r[1]
    T = S.fing.T_design
    Tg = S.fing.max_tensions(tip_force=0.0)[1]
    return dict(
        shaft_encoder_joint_deg={f"x{rr}": res_out * o.g * rr / DEG for rr in gb["ratios"]},
        motor_reduction=N,
        joint_encoder_joint_deg=res_out * o.go / DEG,
        lost_motion_joint_deg=dict(gear_mesh=bl_mesh * o.g / DEG, clutch=bl_clutch * o.g / DEG,
                                   fall_prevention=bl_fp * o.g / DEG, fixed_reduction=o.backlash_out_rad * o.go / DEG,
                                   nut=o.nut_backlash_joint / DEG,
                                   total=lost / DEG),
        tendon_k_per_side=k,
        stretch_joint_deg=dict(pretensioned_20N=T / (2 * k * r) / DEG, slack_20N=T / (k * r) / DEG,
                               pretensioned_gravity=Tg / (2 * k * r) / DEG),
    )


# ---------------------------------------------------------------- BOM, cost, mass, layout
def bom(S, N):
    c = S.cfg
    p = c["parts"]
    gbk = c["gearbox"]["selected"]
    gbo = c["gearbox"]["options"][gbk]
    outo = S.out.cfg
    fp = S.fp
    mux_ch = p["i2c_mux"]["channels"]
    per_joint_cost = 300 + 50 * gbo["parts_bought"] + p["lead_screw"]["price_jpy"] * (S.out.kind == "screw") \
        + 150 * fp["parts"] / 3 + p["encoder"]["price_jpy"] + p["tendon"]["price_jpy"]
    per_joint_mass = 0.035 + (0.035 if S.out.kind == "screw" else 0.012) + 0.012 + 0.003
    common_cost = p["motor"]["price_jpy"] + p["driver"]["price_jpy"] + 2 * p["servo"]["price_jpy"] + p["encoder"]["price_jpy"] + 600
    common_mass = p["motor"]["mass"] + 0.06 + 2 * p["servo"]["mass"] + 0.03
    rows = []
    for label, n in (("finger", S.fing.n), ("hand", S.n_hand)):
        n_mux = math.ceil((n + 1) / mux_ch)
        rows.append(dict(system="stepped_gear", case=label, joints=n,
                         actuators=f"1 motor + 2 servos",
                         electrical_parts=1 + 1 + 2 + (n + 1) + n_mux,
                         mech_parts=n * (gbo["parts_printed"] + gbo["parts_bought"] + outo["parts_printed"] + outo["parts_bought"] + fp["parts"]) + 20,
                         cost_jpy=common_cost + n * per_joint_cost + n_mux * p["i2c_mux"]["price_jpy"],
                         mass_kg=common_mass + n * per_joint_mass))
        cs = p["conventional_servo"]
        vol = n * np.prod(cs["size_mm"]) / 1e6
        rows.append(dict(system="servo_per_joint", case=label, joints=n, actuators=f"{n} servos ({cs['model']})",
                         electrical_parts=n + 1, mech_parts=n * 3, cost_jpy=n * (cs["price_jpy"] + 100) + 800,
                         mass_kg=n * (cs["mass"] + 0.005) + 0.01, volume_L=vol))
    return rows


def hand_layout(S):
    c = S.cfg
    h = c["hand"]["layout"]
    o = S.out.cfg
    rows = []
    for k, g in c["gearbox"]["options"].items():
        L, W, H = g["size_mm"]
        ex_w, ex_h = o["extra_section_mm"]
        jpf = max(f["joints"] for f in c["hand"]["fingers"])
        n_f = len(c["hand"]["fingers"])
        cols = math.ceil(n_f / h["layers"])
        length = jpf * L + h["writer_length_mm"] + h["motor_block_mm"][0]
        width = cols * max(W, ex_w)
        height = h["layers"] * (H + ex_h)
        rows.append(dict(gearbox=k, length_mm=length, width_mm=width, height_mm=height,
                         volume_L=length * width * height / 1e6,
                         forearm_volume_L=np.prod(c["hand"]["forearm_reference_mm"]) / 1e6))
    return rows


# ---------------------------------------------------------------- figures
def figures(S, N, rec, scan):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for case, ls in (("finger", "-"), ("hand", "--")):
        rr = [r for r in rec if r["case"] == case]
        A = [r["amp_deg"] for r in rr]
        ax[0].plot(A, [r["f_peak"] for r in rr], "C0" + ls, label=f"{case}: peak limits ({S.I_peak:.0f} A, {S.V:.0f} V)")
        ax[0].plot(A, [r["f_cont"] for r in rr], "C1" + ls, label=f"{case}: continuous (I_rms ≤ {S.mot.I_cont} A)")
    for A, f in S.cfg["drive"]["targets"]["reciprocation"]:
        ax[0].plot(A, f, "kx", ms=9)
    ax[0].set_xlabel("joint amplitude at 1x stage [deg]")
    ax[0].set_ylabel("reciprocation frequency [Hz]")
    ax[0].set_title(f"Reciprocation by motor reversal (N = {N})")
    ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
    Ns = [r["N"] for r in scan]
    for A, _ in S.cfg["drive"]["targets"]["reciprocation"]:
        ax[1].plot(Ns, [r[f"f{A}_peak"] for r in scan], label=f"{A}° peak")
        ax[1].plot(Ns, [r[f"f{A}_cont"] for r in scan], ":", label=f"{A}° continuous")
    t_min = S.cfg["drive"]["reduction"]["full_load_burst_min_s"]
    bad = [r["N"] for r in scan if not (r["steady_ok"] and r["hand_full_load_burst_s"] >= t_min)]
    for n in bad:
        ax[1].axvspan(n - 1, n + 1, color="r", alpha=0.08, lw=0)
    ax[1].axvline(N, color="k", lw=0.8)
    ax[1].set_xlabel("motor → shaft reduction N (red: excluded)")
    ax[1].set_ylabel("Hz (hand, 20 joints)")
    ax[1].set_title("Choice of reduction ratio")
    ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "reciprocation.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = Setup()
    scan = scan_reduction(S)
    N = choose_N(S, scan)
    rec, rec_targets = reciprocation(S, N)
    est = dict(
        motor=dict(name=S.mot.name, R=S.mot.R, Kt=S.mot.Kt, Ke=S.mot.Ke, J=S.mot.J, I_cont=S.mot.I_cont,
                   general_actuator=general_actuator_params(S.mot, N, S.eta_red)),
        reduction_N=N,
        speeds=joint_speeds(S),
        finger=finger_statics(S),
        torque_power=torque_power(S, N),
        reciprocation_targets=rec_targets,
        sensitivity_J=sensitivity_J(S, N),
        gearbox=gearbox_compare(S),
        output=output_compare(S, N),
        fall=fall_compare(S),
        writer=writer_times(S),
        resolution=resolution(S, N),
        bom=bom(S, N),
        hand_layout=hand_layout(S),
    )
    write_csv("reduction_scan.csv", rnd(scan))
    write_csv("reciprocation.csv", rnd(rec))
    for key in ("speeds", "torque_power", "reciprocation_targets", "gearbox", "output", "fall", "bom", "hand_layout"):
        write_csv(f"{key}.csv", rnd(est[key]))
    (OUT / "estimates.json").write_text(json.dumps(rnd(est), ensure_ascii=False, indent=1))
    figures(S, N, rec, scan)
    print(json.dumps(rnd(est), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
