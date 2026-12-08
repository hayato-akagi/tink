"""Interference and guide check of the exact preselect parts on the simulation's own frames
(the replay viz/web/index.html#preselect draws these poses).

Usage: python -m cad.check_sim [--every 2]
Writes results/checkpoint2/preselect_sim_check.json.
"""
from __future__ import annotations

import argparse
import copy
import json
import time

from cad.build_preselect import RES, run_check
from orf.params import load_config
from orf.preselect_mech import poses, state_from_sim
from orf.sim import RevolverSim
from viz.record_web import program_preselect


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    cfg = copy.deepcopy(load_config())
    cfg["sim"]["writer"]["mechanism"] = "preselect"
    s = RevolverSim(cfg, record_fps=30)
    s.set_pipeline(index_ahead=True, press_hold=True, stage_ahead=True)
    program_preselect(s)
    M = s.mech
    pm = [f.info["pm"] for f in s.frames]
    st = [state_from_sim(M, p) for p in pm]
    FP = [poses(M, x) for x in st]
    # every frame where something switches (commit, latch, clutch mode, turret station)
    keyf = [i for i in range(1, len(pm)) if pm[i]["latch"] != pm[i - 1]["latch"] or pm[i]["st"] != pm[i - 1]["st"]
            or s.frames[i].info["mode"] != s.frames[i - 1].info["mode"] or st[i]["free"] != st[i - 1]["free"]]
    print(f"sim {len(FP)} frames, {time.time() - t0:.0f} s", flush=True)
    res = run_check(FP, every=a.every, keep=keyf)
    n_hit = sum(1 for _, h, _ in res if h)
    worst = {}
    for i, h, g in res:
        for mv, gd, d, lim, what in g:
            key = what
            if key not in worst or d > worst[key][0]:
                worst[key] = [d, lim, i]
    gaps = [dict(what=k, max_gap=v[0], limit=v[1], ok=v[0] <= v[1] + 1e-6, frame=v[2], t=round(s.frames[v[2]].t, 2))
            for k, v in worst.items()]
    out = dict(frames_checked=len(res), frames_total=len(FP), frames_with_overlap=n_hit,
               overlaps=[dict(frame=i, t=round(s.frames[i].t, 2), pairs=h) for i, h, _ in res if h][:60],
               guides=gaps, ok=bool(n_hit == 0 and all(g["ok"] for g in gaps)))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "preselect_sim_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"check: {len(res)} of {len(FP)} sim frames, overlaps in {n_hit}, ok {out['ok']}  {time.time() - t0:.0f} s")
    for g in gaps:
        print(f"  {g['what']:28s} max gap {g['max_gap']:.3f} (<= {g['limit']}) {'OK' if g['ok'] else 'NG'}  t={g['t']}")
    for o in out["overlaps"][:15]:
        print("  overlap", o)


if __name__ == "__main__":
    main()
