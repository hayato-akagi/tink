"""Preselect / commit mechanism against the spec's direct latch (checkpoint 2 study).

Reads the three recordings of the demo (python -m viz.record_web --all) and the
writer speed for G1:G2 step-ups with the 8-slot Geneva.

    python -m analysis.preselect_compare  -> results/checkpoint2/preselect.csv, preselect_phases.csv
"""
import copy
import csv
import json
import pathlib

from orf.params import RESULTS_DIR, load_config
from orf.writer_speed import analyse

WEB = pathlib.Path(__file__).resolve().parents[1] / "viz" / "web"
RUNS = [("direct + ideas 1,2", "data.json"), ("direct, spec 6.2", "data_plain.json")]
# the preselect demo (python -m viz.record_web --preselect) and the same program on the spec's latch
# (--preselect-program-direct): phases differ from the spec demo, so they get their own table
RUNS_PRE = [("preselect, its demo", "data_preselect.json"), ("direct + ideas 1,2, same demo", "data_preselect_direct.json")]


def main():
    out = RESULTS_DIR / "checkpoint2"
    out.mkdir(parents=True, exist_ok=True)
    rows, phases = [], {}
    for label, fn in RUNS + RUNS_PRE:
        d = json.loads((WEB / fn).read_text())
        m, F = d["meta"], d["frames"]
        rows.append(dict(kind="demo", variant=label, total_s=round(m["duration"], 2), wait_writer_s=m.get("wait_writer_s"),
                         knocks=m["knocks"], index_turns=m["index_turns"], commits=m.get("commits", 0),
                         early_commits=m.get("early_commits", 0), write_while_moving_s=m.get("write_while_moving_s")))
        ph = {}
        for a, b in zip(F, F[1:]):
            ph[a["ph"]] = ph.get(a["ph"], 0.0) + b["t"] - a["t"]
        phases[label] = ph
    c = load_config()
    for t1, t2, mod in [(25, 25, 0.8), (32, 16, 0.8333), (36, 12, 0.8333), (40, 10, 0.8)]:
        c2 = copy.deepcopy(c)
        c2["writer"]["geneva"].update(c["writer"]["preselect"]["geneva"])
        c2["writer"]["gears_G1G2"].update(module=mod, teeth=t1, teeth_G1=t1, teeth_G2=t2)
        r = analyse(c2, [c["sim"]["writer"]["ratio"]])[0]
        rows.append(dict(kind="g12_8slot", variant=f"{t1}:{t2}", g12=r["g12"], t_index_s=round(r["t_index_s"], 3),
                         T_forward_peak_mNm=round(r["T_forward_peak_mNm"], 2), margin_forward=round(r["margin_forward"], 2)))
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / "preselect.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(out / "preselect_phases.csv", "w", newline="") as f:
        w = csv.writer(f)
        for runs in (RUNS, RUNS_PRE):
            w.writerow(["phase"] + [l for l, _ in runs])
            for p in phases[runs[0][0]]:
                w.writerow([p] + [round(phases[l].get(p, 0.0), 2) for l, _ in runs])
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
