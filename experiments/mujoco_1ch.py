"""Checkpoint 2: one-channel MuJoCo model vs the numpy model (spec 4.6).

1. frequency response 5-150 Hz (escapement off): shaft-speed ripple and ring
   angle, from the linear model, the numpy time-domain model and MuJoCo
2. escapement on (kick -> hold -> brake): beats, beat times, ring amplitude
3. MuJoCo time step halved
4. L = 0 with the 'general' actuator (spec 4.1)
5. stiffer equality (lock) constraint

The shaft speed is set to the six-channel design value.
Usage: python -m experiments.mujoco_1ch -> results/checkpoint2/mujoco_1ch.{json,csv,png}
"""
from __future__ import annotations

import csv
import json
import math
import pathlib

import numpy as np

from experiments.common import kick_hold_drives, make
from fmf import linear
from fmf.eventsim import Drive, EventSim
from fmf.mjsim import MjSim

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoint2"
A_V = 0.5   # ripple amplitude for the sweep [V]


def one_channel(extra=None):
    d6 = make()
    over = {"resonator": {"n_channels": 1}, "control": {"base_speed_rpm": d6.Omega * 60 / (2 * math.pi)}}
    if extra:
        for k, v in extra.items():
            over.setdefault(k, {}).update(v)
    return make(over)


def lockin(t, x, f):
    M = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(M, x, rcond=None)
    return math.hypot(c[0], c[1])


def dwell(cls, d, f, settle=1.0, periods_min=0.5, **kw):
    om, phi, cur = linear.frf(d, [f])
    V0, I0 = d.base_voltage()
    x0 = dict(w0=d.Omega + A_V * om[0].imag, phi0=[A_V * phi[0, 0].imag],
              dphi0=[A_V * (2j * np.pi * f * phi[0, 0]).imag])
    if cls is MjSim:
        x0["i0"] = (V0 - d.Ke * d.N * d.Omega) / d.R + A_V * cur[0].imag
    n_per = max(1, math.ceil(periods_min * f))
    T = settle + n_per / f
    sim = cls(d, np.array([A_V]), [Drive(0, -1.0)], escapement=False, clip=False, freqs=[f], finger=False, **kw)
    r = sim.run(T, **x0)
    m = r.t >= settle
    return lockin(r.t[m], r.w[m], f), lockin(r.t[m], r.phi[m, 0], f)


def sweep(d):
    freqs = np.unique(np.concatenate([np.geomspace(5, 150, 36), d.f_target, [d.f_target[0] * 0.97, d.f_target[0] * 1.03]]))
    om, phi, _ = linear.frf(d, freqs)
    rows = []
    for f, o, p in zip(freqs, om, phi[:, 0]):
        wn, pn = dwell(EventSim, d, f)
        wm, pm = dwell(MjSim, d, f)
        rows.append(dict(f=f, w_lin=abs(o) * A_V, w_np=wn, w_mj=wm, phi_lin_deg=math.degrees(abs(p) * A_V),
                         phi_np_deg=math.degrees(pn), phi_mj_deg=math.degrees(pm),
                         err_w_mj_vs_lin_pct=(wm / (abs(o) * A_V) - 1) * 100,
                         err_phi_mj_vs_lin_pct=(pm / (abs(p) * A_V) - 1) * 100,
                         err_w_mj_vs_np_pct=(wm / wn - 1) * 100, err_phi_mj_vs_np_pct=(pm / pn - 1) * 100))
    return rows


def escapement_run(cls, d, T=2.0, t_off=1.5, **kw):
    plan = linear.drive_plan(d)
    sim = cls(d, np.zeros(1), kick_hold_drives(d, [0], t_off=t_off, plan=plan), freqs=plan[0], finger=False,
              record_every=2, **kw)
    r = sim.run(T)
    m = (r.t > 1.0) & (r.t < t_off)
    times = [t for t, c, mv in r.beat_times]
    return r, dict(beats=int(r.beats[0]), failed=int(r.failed[0]), late=int(r.late[0]),
                   beats_after_off=sum(1 for t in times if t > t_off),
                   first_beat=times[0] if times else None, t_hold=r.drives[0].t_hold,
                   ring_amp_hold_deg=math.degrees(np.abs(r.phi[m, 0]).max()),
                   w_mean=float(r.w[m].mean()), w_ripple=float(r.w[m].max() - r.w[m].min()),
                   w_min=float(r.w_min), E_drop_mJ=r.E_drop * 1e3), times


def compare_times(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return None
    return float(np.max(np.abs(np.array(a[:n]) - np.array(b[:n]))))


def plot(d, rows, rn, rm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = np.array([r["f"] for r in rows])
    fig, ax = plt.subplots(3, 1, figsize=(8, 10))
    ax[0].loglog(f, [r["w_lin"] for r in rows], "k-", label="linear")
    ax[0].loglog(f, [r["w_np"] for r in rows], "o", mfc="none", label="numpy time domain")
    ax[0].loglog(f, [r["w_mj"] for r in rows], "x", label="MuJoCo")
    ax[0].set_ylabel(f"shaft speed ripple [rad/s]\n({A_V} V drive)"); ax[0].legend()
    ax[1].loglog(f, [r["phi_lin_deg"] for r in rows], "k-")
    ax[1].loglog(f, [r["phi_np_deg"] for r in rows], "o", mfc="none")
    ax[1].loglog(f, [r["phi_mj_deg"] for r in rows], "x")
    ax[1].set_ylabel("ring relative angle [deg]"); ax[1].set_xlabel("ripple frequency [Hz]")
    for a in ax[:2]:
        a.grid(True, which="both", alpha=0.3); a.axvline(d.f_target[0], ls=":", color="gray")
    ax[2].plot(rn.t, np.degrees(rn.phi[:, 0]), lw=0.8, label="numpy")
    ax[2].plot(rm.t, np.degrees(rm.phi[:, 0]), lw=0.8, ls="--", label="MuJoCo")
    ax[2].axhline(math.degrees(d.th), color="k", ls=":"); ax[2].axhline(-math.degrees(d.th), color="k", ls=":")
    ax[2].set_xlabel("t [s]"); ax[2].set_ylabel("ring [deg]"); ax[2].legend()
    ax[2].set_title("escapement on: kick -> hold, brake at 1.5 s")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = one_channel()
    res = {"params": dict(f=d.f_target[0], J_ring=d.J_r[0], K=d.K[0], C=d.C[0], J_shaft=d.J_shaft,
                          Omega=d.Omega, dt=EventSim(d, [0], []).dt)}
    rows = sweep(d)
    with open(OUT / "mujoco_1ch_sweep.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    for key in ("err_w_mj_vs_lin_pct", "err_phi_mj_vs_lin_pct", "err_w_mj_vs_np_pct", "err_phi_mj_vs_np_pct"):
        res["sweep_max_abs_" + key] = max(abs(r[key]) for r in rows)
    rn, en, tn = escapement_run(EventSim, d)
    rm, em, tm = escapement_run(MjSim, d)
    rm2, em2, tm2 = escapement_run(MjSim, d, dt=EventSim(d, [0], []).dt / 2)
    rm3, em3, tm3 = escapement_run(MjSim, d, lock_timeconst_steps=2.0)
    res["escapement"] = dict(numpy=en, mujoco=em, mujoco_half_dt=em2, mujoco_stiff_lock=em3,
                             max_beat_time_diff_ms=compare_times(tn, tm) * 1e3,
                             max_beat_time_diff_half_dt_ms=compare_times(tm, tm2) * 1e3)
    # L = 0 : general actuator (spec 4.1)
    d0 = one_channel({"parts": {"motor": {"L": 0.0}}})
    l0 = []
    for f in (8.0, d0.f_target[0], 40.0, 120.0):
        wn, pn = dwell(EventSim, d0, f)
        wm, pm = dwell(MjSim, d0, f)
        l0.append(dict(f=f, err_w_pct=(wm / wn - 1) * 100, err_phi_pct=(pm / pn - 1) * 100))
    res["L0_general_actuator"] = l0
    plot(d, rows, rn, rm, OUT / "mujoco_1ch.png")
    with open(OUT / "mujoco_1ch.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
