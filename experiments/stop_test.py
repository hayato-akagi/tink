"""Stop behaviour: drive one channel (kick -> hold), switch off, and measure how
many ring cycles it takes to stop and how many extra teeth are fed.

Also checks the lever leak model (face error 10 deg nominal, 90 deg worst) and,
as a sanity check of the self-excitation criterion, a fixed impulse of 1.5x the
critical value.

Usage: python -m experiments.stop_test -> results/checkpoint2/stop_test.csv
"""
from __future__ import annotations

import csv
import math
import pathlib

import numpy as np

from experiments.common import Q_MID, kick_hold_drives, make
from fmf import linear
from fmf.eventsim import EventSim

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoint2"
T_OFF, T_END = 1.0, 2.5


def measure(d, k, E_imp=None):
    plan = linear.drive_plan(d)
    freqs = plan[0]
    sim = EventSim(d, np.zeros(d.n_ch), kick_hold_drives(d, [k], t_off=T_OFF, plan=plan), freqs=freqs,
                   q0=Q_MID, E_imp=E_imp, record_every=2)
    r = sim.run(T_END)
    beats_after = [t for t, c, m in r.beat_times if c == k and t > T_OFF]
    moved_after = sum(1 for t, c, m in r.beat_times if c == k and t > T_OFF and m)
    last_beat = max(beats_after) if beats_after else T_OFF
    contact = np.nonzero(np.abs(r.phi[:, k]) >= d.th - d.zone)[0]
    last_contact = r.t[contact[-1]] if len(contact) else T_OFF
    f = freqs[k]
    return dict(ch=k, f=f, beats_after_off=len(beats_after), teeth_after_off=len(beats_after) / 2,
                max_other_after_off_deg=math.degrees(np.abs(np.delete(r.phi[r.t > T_OFF], k, axis=1)).max()),
                cycles_to_last_beat=(last_beat - T_OFF) * f, cycles_to_no_contact=(last_contact - T_OFF) * f,
                still_beating_at_end=bool(beats_after and last_beat > T_END - 0.3),
                E_leak_total_mJ=float(r.E_leak.sum() * 1e3), ring_amp_end_deg=math.degrees(np.abs(r.phi[r.t > T_END - 0.2, k]).max()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, over, imp in (("face_err_10deg", {}, None), ("face_err_90deg", {"escapement": {"face_error_deg": 90.0}}, None),
                             ("fixed_impulse_1.5x_crit", {}, "crit")):
        d = make(over)
        zeta = linear.modal_damping(d)[:, 1]
        for k in range(d.n_ch):
            E_imp = None
            if imp == "crit":
                E_imp = 1.5 * (d.E_unlock_noload[k] + 2 * math.pi * zeta[k] * 0.5 * d.K[k] * d.th**2)
            res = measure(d, k, E_imp)
            rows.append(dict(case=label, **res))
            print(label, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in res.items()}, flush=True)
    with open(OUT / "stop_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
