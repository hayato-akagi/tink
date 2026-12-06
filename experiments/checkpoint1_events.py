"""Checkpoint 1: stage-A event model checks.

1. single-channel drive with escapement (crosstalk of beats)
2. self-excitation: beats after the drive is switched off, vs E_impulse
3. pairs of channels driven together (misfeeds)
4. all six channels together, clipped at 12 V and ideal supply

Usage: python -m experiments.checkpoint1_events  -> results/checkpoint1/*.csv, *.png
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import pathlib

import numpy as np

from fmf import linear
from fmf.eventsim import Drive, EventSim
from fmf.params import Derived, load_config

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoint1"


Q0 = None  # set in main
Q_MID = np.radians([45.0, 50.0, 40.0])  # start mid-range so joints have room both ways


def beats_in(r, k, t0, t1):
    return sum(1 for t, c in r.beat_times if c == k and t0 <= t <= t1)


FREQS = None  # drive frequencies, set in main from the drive plan


def ES(d, amps, drives, **kw):
    return EventSim(d, amps, drives, freqs=FREQS, **kw)


def steady_amp(r, k, t0, t1):
    m = (r.t >= t0) & (r.t <= t1)
    return math.degrees(np.abs(r.phi[m, k]).max())


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def single_channel(d, amps, T=1.5, tip_force=0.0, tag=""):
    rows, beats_mat, amp_mat = [], [], []
    for k in range(d.n_ch):
        sim = ES(d, amps, [Drive(k, 0.0)], tip_force=tip_force, record_every=4, q0=Q_MID)
        r = sim.run(T)
        amps_ss = [steady_amp(r, j, T - 0.5, T) for j in range(d.n_ch)]
        steady_rate = beats_in(r, k, T - 0.5, T) / 0.5 / (2 * FREQS[k])  # 1.0 = two beats per cycle
        rows.append([k, FREQS[k], amps[k], *amps_ss, *r.beats, r.moved[k], r.blocked[k], r.failed[k],
                     r.late[k], steady_rate, r.V.max(), np.abs(r.i).max(), r.clipped_frac])
        beats_mat.append(r.beats.tolist())
        amp_mat.append(amps_ss)
    n = d.n_ch
    write_csv(OUT / f"single_channel{tag}.csv",
              ["drive_ch", "f_Hz", "amp_V"] + [f"ring_amp_deg_{j}" for j in range(n)]
              + [f"beats_{j}" for j in range(n)] + ["moved", "blocked", "failed", "late",
                                                     "steady_beat_rate", "V_max", "I_max", "clip_frac"], rows)
    return np.array(beats_mat), np.array(amp_mat), rows


def self_excitation(d, amps, factors=(0.0, 0.5, 0.9, 1.1, 1.5, 2.0, 3.0, 5.0), channels=(0, 5)):
    """Drive 0..0.8 s, then off. Count beats after 1.2 s (ring free)."""
    rows = []
    zeta_situ = linear.modal_damping(d)[:, 1]
    for k in channels:
        E_un = d.unlock_work(d.T_drag)
        E_th = 0.5 * d.K[k] * d.th**2
        # per cycle: gain 2(E_imp - E_un), loss 4*pi*zeta*E  -> critical at E = E_th
        crit = E_un + 2 * math.pi * zeta_situ[k] * E_th
        for fac in factors:
            sim = ES(d, amps, [Drive(k, 0.0, 0.8)], E_imp=fac * crit, record_every=4, q0=Q_MID)
            r = sim.run(3.0)
            late_beats = beats_in(r, k, 2.0, 3.0)  # ring has rung down by 2.0 s unless self-excited
            amp_end = steady_amp(r, k, 2.7, 3.0)
            E_star = (fac * crit - E_un) / (2 * math.pi * zeta_situ[k])
            pred_amp = math.degrees(math.sqrt(2 * E_star / d.K[k])) if E_star > E_th else 0.0
            rows.append([k, d.f[k], zeta_situ[k], E_un * 1e3, crit * 1e3, fac, fac * crit * 1e3,
                         late_beats, amp_end, pred_amp])
    write_csv(OUT / "self_excitation.csv",
              ["ch", "f_Hz", "zeta_in_situ", "E_unlock_mJ", "E_imp_crit_mJ", "factor", "E_imp_mJ",
               "beats_after_off", "ring_amp_end_deg", "predicted_limit_cycle_deg"], rows)
    return rows


def pairs(d, amps, T=1.5, clip=True):
    rows = []
    for a, b in itertools.combinations(range(d.n_ch), 2):
        sim = ES(d, amps, [Drive(a, 0.0), Drive(b, 0.0)], clip=clip, record_every=8, q0=Q_MID)
        r = sim.run(T)
        mis = int(sum(r.beats[j] for j in range(d.n_ch) if j not in (a, b)))
        rate_a = beats_in(r, a, T - 0.5, T) / 0.5 / (2 * FREQS[a])
        rate_b = beats_in(r, b, T - 0.5, T) / 0.5 / (2 * FREQS[b])
        rows.append([a, b, *r.beats, mis, round(rate_a, 3), round(rate_b, 3), r.failed[a] + r.failed[b], r.V_cmd.max(), np.abs(r.i).max(),
                     r.clipped_frac])
    write_csv(OUT / f"pairs{'_clip' if clip else '_ideal'}.csv",
              ["a", "b"] + [f"beats_{j}" for j in range(d.n_ch)]
              + ["misfeeds", "rate_a", "rate_b", "failed_driven", "V_cmd_max", "I_max", "clip_frac"], rows)
    return rows


def all_six(d, amps, T=1.5):
    out = {}
    for clip in (True, False):
        sim = ES(d, amps, [Drive(k, 0.0) for k in range(d.n_ch)], clip=clip, record_every=4, q0=Q_MID)
        r = sim.run(T)
        out["clip" if clip else "ideal"] = dict(
            beats=r.beats.tolist(), failed=r.failed.tolist(),
            steady_rate=[round(beats_in(r, k, T - 0.5, T) / 0.5 / (2 * FREQS[k]), 3) for k in range(d.n_ch)],
            ring_amp_deg=[steady_amp(r, j, T - 0.5, T) for j in range(d.n_ch)],
            V_cmd_max=float(r.V_cmd.max()), V_cmd_min=float(r.V_cmd.min()),
            I_max=float(np.abs(r.i).max()), clip_frac=r.clipped_frac)
    return out


def plot_single(d, amps, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = 0
    sim = ES(d, amps, [Drive(k, 0.0, 1.0)], record_every=2, q0=Q_MID)
    r = sim.run(1.6)
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(r.t, r.V, lw=0.6); ax[0].set_ylabel("V [V]")
    ax[1].plot(r.t, r.w * 60 / (2 * math.pi), lw=0.6); ax[1].set_ylabel("shaft [rpm]")
    for j in range(d.n_ch):
        ax[2].plot(r.t, np.degrees(r.phi[:, j]), lw=0.6, label=f"ch{j}")
    ax[2].axhline(math.degrees(d.th), color="k", ls=":"); ax[2].axhline(-math.degrees(d.th), color="k", ls=":")
    ax[2].set_ylabel("ring [deg]"); ax[2].legend(ncol=6, fontsize=7)
    for j, nm in enumerate(d.cfg["finger"]["joints"]):
        ax[3].plot(r.t, np.degrees(r.q[:, j]), label=nm)
    ax[3].set_ylabel("joint [deg]"); ax[3].legend(); ax[3].set_xlabel("t [s]")
    fig.suptitle("ch0 (MCP close) on 0-1.0 s, event model")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    global FREQS
    d = Derived(load_config())
    FREQS, amps = linear.drive_plan(d)
    summary = {"freqs_Hz": FREQS.tolist(), "amps_V": amps.tolist(), "dt": ES(d, amps, []).dt}
    b, a, rows = single_channel(d, amps)
    summary["single_beats"] = b.tolist()
    summary["single_ring_amp_deg"] = np.round(a, 3).tolist()
    summary["single_moved_blocked_failed_late_rate"] = [[int(x) for x in r[-8:-4]] + [round(r[-4], 3)] for r in rows]
    b2, a2, rows2 = single_channel(d, amps, tip_force=d.F_tip, tag="_tip2N")
    summary["single_tip2N_beats_diag"] = np.diag(b2).tolist()
    summary["single_tip2N_moved_blocked_failed_late_rate"] = [[int(x) for x in r[-8:-4]] + [round(r[-4], 3)] for r in rows2]
    summary["single_tip2N_ring_amp_deg"] = np.round(np.diag(a2), 3).tolist()
    summary["self_excitation"] = self_excitation(d, amps)
    pc = pairs(d, amps, clip=True)
    summary["pairs_clip_total_misfeeds"] = int(sum(r[2 + d.n_ch] for r in pc))
    summary["pairs_clip_max_Vcmd"] = float(max(r[-3] for r in pc))
    summary["pairs_clip_rows_with_misfeed"] = [r[:2] + [r[2 + d.n_ch]] for r in pc if r[2 + d.n_ch]]
    summary["pairs_clip_min_rate"] = float(min(min(r[3 + d.n_ch], r[4 + d.n_ch]) for r in pc))
    summary["pairs_clip_worst"] = [r[:2] + r[3 + d.n_ch:5 + d.n_ch] for r in pc if min(r[3 + d.n_ch], r[4 + d.n_ch]) < 0.95]
    summary["modal"] = linear.modal_damping(d).tolist()
    summary["all_six"] = all_six(d, amps)
    plot_single(d, amps, OUT / "event_ch0.png")
    with open(OUT / "events_summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
