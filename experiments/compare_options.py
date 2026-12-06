"""Checkpoint 1: compare drive / inertia options for crosstalk and voltage.

Usage: python -m experiments.compare_options -> results/checkpoint1/options.csv
"""
from __future__ import annotations

import csv
import itertools
import math
import pathlib

import numpy as np

from fmf import linear
from fmf.eventsim import Drive, EventSim
from fmf.params import Derived, load_config

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoint1"
Q_MID = np.radians([45.0, 50.0, 40.0])
T = 1.5

OPTIONS = {
    "A_peak_m1.3": {"control": {"drive_at": "peak", "drive_margin": 1.3}},
    "B_design_m1.3": {"control": {"drive_at": "design", "drive_margin": 1.3}},
    "C_peak_m1.3_low_only": {"control": {"drive_at": "peak", "drive_margin": [1.3, 1.3, 1.1, 1.1, 1.1, 1.1]}},
    "D_peak_m1.3_fly2x": {"control": {"drive_at": "peak", "drive_margin": 1.3}, "parts": {"flywheel": {"J": 1.9e-4}}},
    "E_peak_m1.3_fly4x": {"control": {"drive_at": "peak", "drive_margin": 1.3}, "parts": {"flywheel": {"J": 5.6e-4}}},
    "F_design_m1.3_fly2x": {"control": {"drive_at": "design", "drive_margin": 1.3}, "parts": {"flywheel": {"J": 1.9e-4}}},
}


def rate(r, k, f):
    return sum(1 for t, c in r.beat_times if c == k and t >= T - 0.5) / 0.5 / (2 * f)


def evaluate(over):
    d = Derived(load_config(overrides=over))
    freqs, amps = linear.drive_plan(d)
    single_rate, single_xamp = [], 0.0
    for k in range(d.n_ch):
        r = EventSim(d, amps, [Drive(k, 0.0)], q0=Q_MID, freqs=freqs, record_every=8).run(T)
        single_rate.append(rate(r, k, freqs[k]))
        m = r.t >= T - 0.5
        others = [math.degrees(np.abs(r.phi[m, j]).max()) for j in range(d.n_ch) if j != k]
        single_xamp = max(single_xamp, max(others))
    mis, worst, vmax, imax = 0, 9.9, 0.0, 0.0
    for a, b in itertools.combinations(range(d.n_ch), 2):
        r = EventSim(d, amps, [Drive(a, 0.0), Drive(b, 0.0)], q0=Q_MID, freqs=freqs, record_every=8).run(T)
        mis += int(sum(r.beats[j] for j in range(d.n_ch) if j not in (a, b)))
        worst = min(worst, rate(r, a, freqs[a]), rate(r, b, freqs[b]))
        vmax = max(vmax, r.V_cmd.max()); imax = max(imax, np.abs(r.i).max())
    V0, I0 = d.base_voltage()
    return dict(J_shaft=d.J_shaft, ratio_rings_to_shaft=d.n_ch * d.J_r / d.J_shaft,
                freqs=" ".join(f"{x:.1f}" for x in freqs), amps=" ".join(f"{x:.2f}" for x in amps),
                sum_amps=amps.sum(), V_base=V0, V_all6_peak=V0 + amps.sum(),
                single_min_rate=min(single_rate), single_max_other_ring_deg=single_xamp,
                pair_misfeeds=mis, pair_min_rate=worst, pair_Vcmd_max=vmax, pair_I_max=imax)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, over in OPTIONS.items():
        res = evaluate(over)
        rows.append({"option": name, **res})
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    with open(OUT / "options.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
