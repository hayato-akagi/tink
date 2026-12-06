"""Checkpoint 1: energy / torque budget of the escapement mechanism.

Usage: python -m analysis.budget  ->  results/checkpoint1/budget.{md,json}, frf.png
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from fmf import finger as fg
from fmf import linear
from fmf.params import Derived, load_config

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoint1"
deg = math.degrees


def slip(d, T_net, J_eff, Omega):
    """Time and arrival speed for one beat under constant torque, speed capped at Omega."""
    a = T_net / J_eff
    th = d.beat
    t_free = math.sqrt(2 * th / a)
    v_free = a * t_free
    if v_free <= Omega:
        return t_free, v_free
    t1 = Omega / a
    th1 = 0.5 * a * t1**2
    return t1 + (th - th1) / Omega, Omega


def budget(d: Derived) -> dict:
    r = {}
    F = d.F_design
    Tr, Tl = d.screw(F)
    J_eff = d.J_sleeve + d.g_diff**2 * d.J_nut
    r["lead_mm"] = d.lead * 1e3
    r["lead_angle_deg"] = deg(math.atan(d.lead / (math.pi * d.d_mean)))
    r["self_locking"] = Tl > 0
    r["nut_torque_raise"] = Tr
    r["nut_torque_lower"] = Tl
    r["screw_eff_fwd"] = F * d.lead / (2 * math.pi) / Tr
    r["T_drag"] = d.T_drag
    # pallet torques: static range of nut torque is [max(Tl,0)? , Tr]; take worst case
    T_pal_max = d.T_drag + d.g_diff * Tr
    T_pal_min = d.T_drag - d.g_diff * Tr
    r["T_pallet_max"] = T_pal_max
    r["T_pallet_min"] = T_pal_min
    r["F_tangential_max"] = T_pal_max / d.R_e
    E_un_max = d.unlock_work(T_pal_max)
    E_un_mid = d.unlock_work(d.T_drag)
    r["E_unlock_max"] = E_un_max
    r["E_unlock_noload"] = E_un_mid
    # per channel
    E_ring = 0.5 * d.K * d.amp_target**2
    E_th = 0.5 * d.K * d.th**2
    Q = 1 / (2 * d.zeta)
    supply = 2 * math.pi * E_ring / Q
    per_cycle_unlock = 2 * E_un_max
    k_lin = d.K / (2 * d.spring_radius**2)
    # self-excitation: per cycle gain 2(Eimp - Eun) vs loss (2pi/Q)E at E >= E_th
    E_imp_crit = E_un_max + math.pi * E_th / Q
    E_imp_crit0 = d.unlock_work(max(T_pal_min, 0)) + math.pi * E_th / Q
    # slip timing
    t_slip_resist, v_resist = slip(d, d.T_drag - d.g_diff * Tr, J_eff, d.Omega)
    t_slip_aid, v_aid = slip(d, d.T_drag - d.g_diff * Tl, J_eff, d.Omega)
    t_slip_free, v_free = slip(d, d.T_drag, J_eff, d.Omega)
    half_period = 1 / (2 * d.f)
    E_drop = 0.5 * J_eff * np.array([v_resist, v_aid, v_free]) ** 2
    r["J_eff_sleeve"] = J_eff
    r["t_slip"] = {"against_10N": t_slip_resist, "aided_10N": t_slip_aid, "no_load": t_slip_free}
    r["v_arrival"] = {"against_10N": v_resist, "aided_10N": v_aid, "no_load": v_free}
    r["E_drop"] = dict(zip(["against_10N", "aided_10N", "no_load"], E_drop.tolist()))
    q_tooth = d.joint_per_tooth
    rate_cap = np.minimum(d.f, 1 / (2 * t_slip_resist))  # teeth/s limited by slip time
    ch = []
    for k in range(d.n_ch):
        ch.append(dict(
            k=k, f=d.f[k], K=d.K[k], k_spring_N_per_mm=k_lin[k] / 1e3,
            spring_defl_mm=d.spring_radius * d.amp_target * 1e3,
            E_ring_mJ=E_ring[k] * 1e3, E_th_mJ=E_th[k] * 1e3, supply_mJ=supply[k] * 1e3,
            unlock_per_cycle_mJ=per_cycle_unlock * 1e3,
            unlock_over_supply=per_cycle_unlock / supply[k],
            E_imp_crit_mJ=E_imp_crit[k] * 1e3,
            E_imp_crit_lightest_mJ=E_imp_crit0[k] * 1e3,
            half_period_ms=half_period[k] * 1e3,
            slip_fits=bool(t_slip_resist < half_period[k]),
            joint_speed_dps=deg(q_tooth) * d.f[k],
            joint_speed_loaded_dps=deg(q_tooth) * rate_cap[k],
        ))
    r["channels"] = ch
    r["joint_per_tooth_deg"] = deg(q_tooth)
    r["joint_per_beat_deg"] = deg(q_tooth) / 2
    # power and motor
    P_drag = d.n_ch * d.T_drag * d.Omega
    V0, I0 = d.base_voltage()
    T_shaft = d.shaft_load_torque()
    r["P_drag_W"] = P_drag
    r["T_shaft"] = T_shaft
    r["V_base"] = V0
    r["I_base"] = I0
    r["P_elec_base"] = V0 * I0
    r["P_copper_base"] = I0**2 * d.R
    # tendon work at full speed (fastest channel, 10 N)
    x_rate = d.g_diff * d.lead / d.Z * d.f[-1]
    r["P_tendon_max_W"] = F * x_rate
    # minimum shaft speed: no-load slip should not be capped too much -> report Omega needed for free slip
    r["Omega_rad_s"] = d.Omega
    r["Omega_needed_free_slip"] = v_free
    # backlash -> joint angle
    e = d.cfg["escapement"]
    diff_bl = e["diff_backlash"] / e["diff_pitch_radius"]         # rad at sleeve/nut
    spl_bl = e["spline_backlash"] / e["spline_radius"]            # rad at nut
    nut_to_joint = d.lead / (2 * math.pi * d.r_pulley)
    r["backlash_joint_deg"] = {
        "differential": deg(diff_bl * nut_to_joint),
        "spline": deg(spl_bl * nut_to_joint),
        "sum": deg((diff_bl + spl_bl) * nut_to_joint),
    }
    return r


def finger_loads(d: Derived) -> dict:
    out = {}
    q_ext = np.zeros(3)
    for name, ftip in [("gravity_only", 0.0), ("tip_2N", d.F_tip)]:
        worst = np.zeros(3)
        rng = [np.linspace(lo, hi, 10) for lo, hi in d.q_range]
        for q1 in rng[0]:
            for q2 in rng[1]:
                for q3 in rng[2]:
                    T = fg.tendon_tensions(d, np.array([q1, q2, q3]), ftip)
                    worst = np.maximum(worst, np.abs(T))
        out[name] = {"extended": fg.tendon_tensions(d, q_ext, ftip).tolist(), "worst_over_range": worst.tolist()}
    # coupling: collar travel per joint for full range, and what MCP flexion does to the others
    full = d.q_range[:, 1]
    out["collar_travel_mm"] = (d.Rm @ full * 1e3).tolist()
    out["coupling_ratio"] = d.r_pass / d.r_pulley
    out["no_coupling_travel_mm"] = (d.r_pulley * full * 1e3).tolist()
    return out


def required_voltage(d: Derived, E_unlock: float) -> dict:
    C_eq = linear.escapement_damping(d, np.full(d.n_ch, E_unlock))
    a0, i0, w0 = linear.required_amplitudes(d)
    a1, i1, w1 = linear.required_amplitudes(d, C=C_eq)
    peaks = linear.ring_peaks(d)
    V0, I0 = d.base_voltage()
    return dict(
        f_peak=peaks.tolist(),
        amp_V_no_escapement=a0.tolist(), amp_V=a1.tolist(), amp_I=i1.tolist(),
        speed_ripple_rpm=(w1 * 60 / (2 * math.pi)).tolist(),
        zeta_eq=(C_eq / (2 * np.sqrt(d.K * d.J_r))).tolist(),
        V_peak_all=V0 + a1.sum(), I_peak_all=I0 + i1.sum(),
        V_peak_single=(V0 + a1).tolist(), I_peak_single=(I0 + i1).tolist(),
    )


def frf_plot(d: Derived, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fr = np.geomspace(5, 150, 3000)
    om, phi, cur = linear.frf(d, fr)
    fig, ax = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    ax[0].loglog(fr, np.abs(om) * 60 / (2 * np.pi), "k")
    ax[0].set_ylabel("shaft speed ripple\n[rpm / V]")
    for k in range(d.n_ch):
        ax[1].loglog(fr, np.degrees(np.abs(phi[:, k])), label=f"ch{k} {d.f[k]:.1f} Hz")
        for a in ax:
            a.axvline(d.f[k], color=f"C{k}", lw=0.5, ls=":")
    ax[1].set_ylabel("ring amplitude\n[deg / V]")
    ax[1].legend(fontsize=8, ncol=3)
    ax[2].loglog(fr, np.abs(cur), "k")
    ax[2].set_ylabel("current ripple\n[A / V]")
    ax[2].set_xlabel("ripple frequency [Hz]")
    for a in ax:
        a.grid(True, which="both", alpha=0.3)
    fig.suptitle("Linear FRF (no escapement), dotted = design f_k")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    res = {}
    for lead in [cfg["parts"]["lead_screw"]["lead"], cfg["parts"]["lead_screw"]["lead_alt"]]:
        d = Derived(cfg, lead=lead)
        b = budget(d)
        b["voltage"] = required_voltage(d, b["E_unlock_max"])
        res[f"lead_{lead*1e3:.0f}mm"] = b
    d = Derived(cfg)
    res["finger"] = finger_loads(d)
    res["inertia"] = {"J_shaft": d.J_shaft, "J_motor_ref": d.J_motor_ref, "J_rings_total": d.n_ch * d.J_r,
                      "ratio_one_ring_to_shaft": d.J_r / d.J_shaft}
    frf_plot(d, OUT / "frf.png")
    with open(OUT / "budget.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
