"""Checkpoint 2: single and simultaneous drive with the final settings (nominal plant).

Usage: python -m experiments.checkpoint2_summary -> results/checkpoint2/summary.json
"""
from __future__ import annotations

import json
import pathlib

from experiments.common import make, pairs_all, single_all, summarize_pairs

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "checkpoint2"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = make()
    s = single_all(d)
    rows = pairs_all(d)
    diff = [r for r in rows if d.ch_joint[r["a"]] != d.ch_joint[r["b"]]]
    same = [r for r in rows if d.ch_joint[r["a"]] == d.ch_joint[r["b"]]]
    res = dict(single=s, pairs_different_joints=summarize_pairs(diff), pairs_same_joint=summarize_pairs(same),
               pairs=rows)
    with open(OUT / "summary.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "pairs"}, indent=1, default=float))


if __name__ == "__main__":
    main()
