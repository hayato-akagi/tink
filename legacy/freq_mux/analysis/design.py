"""Checkpoint 2: design values after the checkpoint-1 decisions.

Usage: python -m analysis.design -> results/checkpoint2/design.json
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from fmf import finger as fg
from fmf import linear
from fmf.params import Derived, load_config, min_shaft_speed, slip_time

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoint2"


def per_channel(d: Derived) -> list[dict]:
    zeta_situ = linear.modal_damping(d)[:, 1]
    E_drop_max = 0.5 * d.J_eff * d.Omega**2   # arrival speed is capped by the shaft speed
    rows = []
    for k in range(d.n_ch):
        E_th = 0.5 * d.K[k] * d.th**2
        E5 = 0.5 * d.K[k] * d.amp_target**2
        crit = d.E_unlock_noload[k] + 2 * math.pi * zeta_situ[k] * E_th
        leak = d.leak_fraction(k) * E_drop_max
        rows.append(dict(
            ch=k, joint=d.joint_names[d.ch_joint[k]], dir="close" if d.ch_dir[k] > 0 else "open",
            f_Hz=d.f_target[k], J_ring=d.J_r[k], ring_mass_g_at_25mm=d.J_r[k] / 0.025**2 * 1e3,
            K_Nm_per_rad=d.K[k], spring_N_per_mm=d.K[k] / (2 * d.spring_radius**2) / 1e3,
            spring_defl_mm_at_max=d.spring_radius * d.amp_max * 1e3,
            spring_force_N_at_max=d.K[k] / (2 * d.spring_radius**2) * d.spring_radius * d.amp_max,
            T_drag_mNm=d.T_drag[k] * 1e3, E_unlock_noload_mJ=d.E_unlock_noload[k] * 1e3,
            E_unlock_worst_mJ=d.E_unlock_worst[k] * 1e3,
            wall_ratio=d.E_unlock_worst[k] / d.zone / (d.K[k] * d.th),
            E_ring_5deg_mJ=E5 * 1e3, supply_per_cycle_mJ=4 * math.pi * d.zeta * E5 * 1e3,
            unlock_per_cycle_over_supply=2 * d.E_unlock_worst[k] / (4 * math.pi * d.zeta * E5),
            zeta_in_situ=zeta_situ[k], E_imp_crit_mJ=crit * 1e3,
            leak_fraction=d.leak_fraction(k), E_leak_max_mJ=leak * 1e3, crit_over_leak=crit / leak,
            Omega_min_rad_s=d.Omega_min_per_ch[k],
        ))
    return rows


def flywheel_effect(cfg) -> dict:
    out = {}
    for name, J in (("without_flywheel", 0.0), ("with_flywheel", cfg["parts"]["flywheel"]["J"])):
        c = json.loads(json.dumps(cfg)); c["parts"]["flywheel"]["J"] = J
        d = Derived(c)
        f, a, kick, hold = linear.drive_plan(d)
        C_eq = linear.escapement_damping(d, d.E_unlock_noload)
        _, I, W = linear.required_amplitudes(d, C=C_eq, freqs=f)
        V0, I0 = d.base_voltage()
        out[name] = dict(J_shaft=d.J_shaft, ring_to_shaft=float(d.J_r.sum() / d.J_shaft), amp_V=a.tolist(),
                         amp_I=I.tolist(), kick_V=kick.tolist(), speed_ripple_rpm=(W * 60 / 2 / math.pi).tolist(),
                         sum_amp_V=float(a.sum()), V_base=V0, I_base=I0,
                         kick_peak_V_single=(V0 + kick).tolist(), kick_peak_I_single=(I0 + I * kick / a).tolist())
    return out


def shaft_speed(d: Derived) -> dict:
    t_half = 1 / (2 * d.f_target)
    a_d = d.alpha_design()
    tooth = 2 * math.pi / d.Z
    return dict(
        beat_deg=math.degrees(d.beat), tooth_deg=math.degrees(tooth),
        Omega_min_beat_rad_s=d.Omega_min_per_ch.tolist(),
        Omega_min_tooth_rad_s=[min_shaft_speed(tooth, a, t) for a, t in zip(a_d, t_half)],
        Omega_kinematic_only_beat=(d.beat / t_half).tolist(),
        Omega_min=d.Omega_min, Omega=d.Omega, rpm=d.Omega * 60 / (2 * math.pi),
        P_drag_W=float(d.T_drag.sum() * d.Omega), V_base=d.base_voltage()[0], I_base=d.base_voltage()[1],
        slip_time_design_ms=[slip_time(d.beat, a, d.Omega)[0] * 1e3 for a in a_d],
        half_period_ms=(t_half * 1e3).tolist(),
    )


def coupling_and_backlash(d: Derived) -> dict:
    e = d.cfg["escapement"]
    nut_to_joint = d.lead / (2 * math.pi * d.r_pulley)
    diff = e["diff_backlash"] / e["diff_pitch_radius"]                    # at the nut
    rev = d.g_diff * e["reverse_meshes"] * e["reverse_backlash"] / e["reverse_pitch_radius"]  # sleeve B side -> nut
    spl = e["spline_backlash"] / e["spline_radius"]
    full = d.q_range[:, 1]
    q = np.zeros(3); q[0] = full[0]
    return dict(
        coupling_ratio=d.r_pass / d.r_pulley,
        collar_travel_mm=(d.Rm @ full * 1e3).tolist(),
        distal_change_when_MCP_full_deg=[math.degrees(x) for x in -np.linalg.solve(d.Rm, np.array([0, d.r_pass, d.r_pass]) * full[0])[1:]],
        design_tension_N=d.F_design.tolist(),
        tension_tip2N_extended=fg.tendon_tensions(d, np.zeros(3), d.F_tip).tolist(),
        joint_per_tooth_deg=math.degrees(d.joint_per_tooth),
        backlash_joint_deg=dict(differential=math.degrees(diff * nut_to_joint),
                                reverse_stage=math.degrees(rev * nut_to_joint),
                                spline=math.degrees(spl * nut_to_joint),
                                total_open_side=math.degrees((diff + rev + spl) * nut_to_joint),
                                total_close_side=math.degrees((diff + spl) * nut_to_joint)),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    d = Derived(cfg)
    res = dict(channels=per_channel(d), flywheel=flywheel_effect(cfg), shaft=shaft_speed(d),
               finger=coupling_and_backlash(d),
               modal=linear.modal_damping(d).tolist(), drive_plan=[x.tolist() for x in linear.drive_plan(d)],
               J_shaft=d.J_shaft, ring_total=float(d.J_r.sum()))
    with open(OUT / "design.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
