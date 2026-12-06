"""Drive-frequency calibration with as-built spring errors (control table update).

Calibration uses only what the real machine can measure: the joint angle.
For each channel, dwell briefly (0.4 s, from rest) at frequencies around the
table value with the nominal amplitude (no kick) and count the teeth fed
(moved beats). Near the peak the ring builds up sooner and feeds more teeth;
the centroid of the counts above half their maximum becomes the new entry.
(A long dwell or the kick amplitude saturates at one tooth per cycle and the
band gets flat, which biased the first version by up to 2.4 %.)

Usage: python -m experiments.calibration -> results/checkpoint2/calibration.{csv,json}
"""
from __future__ import annotations

import csv
import json
import math
import pathlib

import numpy as np

from experiments.common import make, pairs_all, single_all, summarize_pairs
from fmf import linear
from fmf.eventsim import Drive, EventSim

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoint2"
SPAN = 0.06       # +-6 % around the table value
STEP = 0.005
DWELL = 0.4


def start_pose(d, k):
    q = np.radians([45.0, 50.0, 40.0])
    j = d.ch_joint[k]
    lo, hi = d.q_range[j]
    q[j] = lo + math.radians(5) if d.ch_dir[k] > 0 else hi - math.radians(5)
    return q


def calibrate(d):
    freqs, a, kick, hold = linear.drive_plan(d)
    new = freqs.copy()
    curves = []
    for k in range(d.n_ch):
        grid = freqs[k] * (1 + np.arange(-SPAN, SPAN + 1e-9, STEP))
        fed = []
        for f in grid:
            fr = freqs.copy(); fr[k] = f
            sim = EventSim(d, np.zeros(d.n_ch), [Drive(k, 0.0, amp=a[k])], freqs=fr,
                           q0=start_pose(d, k), record_every=64)
            r = sim.run(DWELL)
            fed.append(int(r.moved[k]))
        fed = np.array(fed, float)
        if fed.max() > 0:
            ok = fed >= 0.5 * fed.max()
            new[k] = float((grid[ok] * fed[ok]).sum() / fed[ok].sum())
        curves.append((grid.tolist(), fed.tolist()))
    return new, curves


def evaluate(d):
    s = single_all(d)
    rows = pairs_all(d)
    diff = summarize_pairs([r for r in rows if d.ch_joint[r["a"]] != d.ch_joint[r["b"]]])
    same = summarize_pairs([r for r in rows if d.ch_joint[r["a"]] == d.ch_joint[r["b"]]])
    return dict(single_min_rate=min(x["rate"] for x in s), single_misfeeds=sum(x["misfeeds"] for x in s),
                single_max_other_deg=max(x["max_other"] for x in s),
                **{"pairs_" + k: v for k, v in diff.items()}, **{"same_joint_" + k: v for k, v in same.items()})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    cases = {"alt_+-5%": [1.05, 0.95, 1.05, 0.95, 1.05, 0.95], "alt_-+5%": [0.95, 1.05, 0.95, 1.05, 0.95, 1.05]}
    for i in range(2):
        cases[f"random{i}"] = (1 + rng.uniform(-0.05, 0.05, 6)).round(4).tolist()
    rows, detail = [], {}
    for name, err in cases.items():
        d = make({"resonator": {"spring_error": err}})
        C_eq = linear.escapement_damping(d, d.E_unlock_noload)
        true_pk = linear.ring_peaks(d, C=C_eq, fine=True)
        before = evaluate(d)
        cal, curves = calibrate(d)
        d2 = make({"resonator": {"spring_error": err}, "control": {"drive_freqs": cal.tolist()}})
        after = evaluate(d2)
        detail[name] = dict(spring_error=err, true_peak=true_pk.tolist(), table_before=d.drive_freqs.tolist(),
                            table_after=cal.tolist(), err_before_pct=((d.drive_freqs / true_pk - 1) * 100).tolist(),
                            err_after_pct=((cal / true_pk - 1) * 100).tolist(), before=before, after=after,
                            curves=curves)
        for tag, ev in (("before", before), ("after", after)):
            rows.append(dict(case=name, stage=tag, **{k: v for k, v in ev.items() if not k.endswith("_bad")},
                             bad=str(ev["pairs_bad"])))
        print(name, "err%", np.round((np.array(err) - 1) * 100, 1), "\n  table err before",
              np.round(detail[name]["err_before_pct"], 2), "after", np.round(detail[name]["err_after_pct"], 2),
              "\n  before", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in before.items()},
              "\n  after ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in after.items()}, flush=True)
    with open(OUT / "calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(OUT / "calibration.json", "w") as f:
        json.dump(detail, f, indent=1, default=float)


if __name__ == "__main__":
    main()
