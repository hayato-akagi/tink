"""Demo program time with the ways of overlapping writing and motion, and
writer gear ratios (checkpoint 2 study).

    python -m analysis.pipeline_compare   -> results/checkpoint2/pipeline.csv, pipeline_phases.csv
"""
from __future__ import annotations

import csv
import time

import numpy as np

from orf.params import RESULTS_DIR, load_config
from orf.sim import RevolverSim
from viz.record_web import program

OUT = RESULTS_DIR / "checkpoint2"
VARIANTS = [
    ("仕様どおり（298:1）", 298, False, False, False),
    ("案1＋案2（298:1）", 298, True, True, False),
    ("案1＋案2＋案3（298:1）", 298, True, True, True),
    ("減速比 100:1 だけ", 100, False, False, False),
    ("100:1＋案1＋案2", 100, True, True, False),
    ("100:1＋案1＋案2＋案3", 100, True, True, True),
]


def run(ratio, ia, ph, fly):
    c = load_config()
    c["sim"]["writer"]["ratio"] = ratio
    c["sim"]["writer"]["pipeline"].update(index_ahead=ia, press_hold=ph, off_on_the_fly=fly)
    s = RevolverSim(c, record_fps=10)
    program(s)
    durs = {p: d for p, d, q in s.phase_log}
    last = {p: q for p, d, q in s.phase_log}
    return s, durs, last


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ph_rows = [], {}
    for name, ratio, ia, ph, fly in VARIANTS:
        w = time.time()
        s, durs, last = run(ratio, ia, ph, fly)
        writer_t = sum(1 for f in s.frames if f.info["wdir"] != 0) / 10
        rows.append(dict(variant=name, ratio=ratio, index_ahead=ia, press_hold=ph, off_on_the_fly=fly,
                         total_s=s.t, writer_turning_s=writer_t, knocks=s.n_rev, index_turns=s.n_fwd,
                         max_I_A=max(abs(f.info["I"]) for f in s.frames),
                         max_tension_N=max(max(f.info["T"]) for f in s.frames),
                         catch_tension_peak_N=max(s.max_case_hit), fly_done=s.fly_done, fly_fallback=s.fly_fallback,
                         final_q=" ".join(f"{x:.1f}" for x in np.degrees(s.q()))))
        for p, d in durs.items():
            ph_rows.setdefault(p, {"phase": p})[name] = d
            ph_rows[p][name + " 終わりの角度"] = " ".join(f"{x:.1f}" for x in last[p])
        print(f"{name}: {s.t:.1f} s (writer {writer_t:.1f} s), knocks {s.n_rev}, index {s.n_fwd}, "
              f"catch T {max(s.max_case_hit):.1f} N, fly {s.fly_done}/{s.fly_done + s.fly_fallback}  [{time.time() - w:.0f} s]")
    for fn, rr in (("pipeline.csv", rows), ("pipeline_phases.csv", list(ph_rows.values()))):
        keys = []
        for r in rr:
            keys += [k for k in r if k not in keys]
        with open(OUT / fn, "w", newline="") as f:
            wcsv = csv.DictWriter(f, fieldnames=keys, restval="")
            wcsv.writeheader()
            for r in rr:
                wcsv.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
