"""Run the demo program on the provisional MuJoCo model and write it for the browser viewer.

Usage: python -m viz.record_web  -> viz/web/data.json
Then:  python -m http.server 8770 -d viz/web   and open http://localhost:8770
"""
from __future__ import annotations

import json
import pathlib
import time

import mujoco
import numpy as np

from fmf.sim import STAGES, FingerSim

OUT = pathlib.Path(__file__).resolve().parent / "web"
GEOM_TYPES = {int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
              int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder", int(mujoco.mjtGeom.mjGEOM_BOX): "box"}


def program(s: FingerSim):
    """The demo: each entry is (label, action). Labels show in the viewer."""
    P = []

    def step(label, fn):
        P.append(label)
        s.phase = label
        fn()

    step("待機", lambda: s.pause(0.4))
    # グー: MCP and PIP at 1x, DIP at 1/2; stop on MCP, then rewrite to finish DIP
    step("グー：段を書き込む（MCP 速、PIP 速、DIP 中）", lambda: s.write({"MCP": "F1", "PIP": "F1", "DIP": "F2"}))
    step("グー：モーター正転", lambda: s.run_until(+1, "MCP", 80))
    step("グー：MCP・PIP を停止、DIP を速に", lambda: s.write({"MCP": "S", "PIP": "S", "DIP": "F1"}))
    step("グー：DIP を曲げ切る", lambda: s.run_until(+1, "DIP", 72))
    step("グー", lambda: s.pause(0.4))
    # パー: open all at 1x reverse; DIP finishes first, then the rest
    step("パー：逆転の段を書き込む", lambda: s.write({"MCP": "R1", "PIP": "R1", "DIP": "R1"}))
    step("パー：モーター正転（逆転の段で伸びる）", lambda: s.run_until(+1, "DIP", 3))
    step("パー：DIP を停止", lambda: s.write({"DIP": "S"}))
    step("パー：MCP・PIP を伸ばし切る", lambda: s.run_until(+1, "MCP", 3))
    step("パー：左右の振りを書き込む", lambda: s.write({"MCP": "S", "PIP": "S", "ABD": "F2"}))
    step("パー：広げる（正転）", lambda: s.run_until(+1, "ABD", 15))
    step("パー：反対側へ（逆転）", lambda: s.run_until(-1, "ABD", -15))
    step("パー：まっすぐに戻す", lambda: s.run_until(+1, "ABD", 0))
    step("パー", lambda: s.pause(0.3))
    # 手招き: MCP small (1/4), PIP and DIP large (1x); reversal only
    step("手招き：段を書き込む（ABD 停止、MCP 遅、PIP・DIP 速）", lambda: s.write({"ABD": "S", "MCP": "F4", "PIP": "F1", "DIP": "F1"}))

    def beckon():
        for _ in range(3):
            s.run_until(+1, "PIP", 65)
            s.run_until(-1, "PIP", 5)
    step("手招き：モーターの正転・逆転だけで往復", beckon)
    # トントン: MCP only, small and fast
    step("トントン：段を書き込む（MCP 速、ほかは停止）", lambda: s.write({"MCP": "F1", "PIP": "S", "DIP": "S"}))

    def tap():
        for _ in range(4):
            s.run_until(+1, "MCP", 22)
            s.run_until(-1, "MCP", 3)
    step("トントン：小さく速い往復", tap)
    step("おわり", lambda: s.pause(0.5))
    return P


def main(fps: int = 50):
    t0 = time.time()
    s = FingerSim(record_fps=fps)
    phases = program(s)
    m = s.m
    geoms = []
    for g in range(m.ngeom):
        typ = GEOM_TYPES.get(int(m.geom_type[g]))
        if typ is None or m.geom_rgba[g, 3] == 0:
            continue
        geoms.append(dict(name=m.geom(g).name, type=typ, body=int(m.geom_bodyid[g]), size=np.round(m.geom_size[g], 5).tolist(),
                          pos=np.round(m.geom_pos[g], 5).tolist(), quat=np.round(m.geom_quat[g], 5).tolist(),
                          rgba=np.round(m.geom_rgba[g], 3).tolist(), group=int(m.geom_group[g])))
    frames = []
    for f in s.frames:
        frames.append(dict(t=round(f.t, 4),
                           p=np.round(f.xpos[1:], 5).ravel().tolist(), q=np.round(f.xquat[1:], 5).ravel().tolist(),
                           ten=[np.round(w, 5).ravel().tolist() for w in f.tendons],
                           rpm=round(f.info["rpm"], 1), V=round(f.info["V"], 2), I=round(f.info["I"], 2),
                           st=f.info["stage"], ja=[round(x, 2) for x in f.info["q"]], T=[round(x, 2) for x in f.info["T"]],
                           ph=f.info["phase"], wr=f.info["writer"]))
    meta = dict(fps=fps, n=s.n, joints=s.names, nbody=m.nbody - 1, stages=list(STAGES), stage_ratio=STAGES,
                bodies=[m.body(b).name for b in range(1, m.nbody)], tendons=[m.tendon(i).name for i in range(m.ntendon)],
                phases=phases, N=s.N, shaft_rpm=s.cfg["drive"]["shaft_rpm"],
                gearbox=s.cfg["gearbox"]["selected"], output=s.cfg["output"]["selected"],
                k_tendon=s.meta["k_tendon"], r_drum=s.meta["r_drum"], r_drum_model=s.meta["r_drum_model"],
                motor=s.mot.name, duration=s.frames[-1].t)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data.json").write_text(json.dumps(dict(meta=meta, geoms=geoms, frames=frames), ensure_ascii=False,
                                              separators=(",", ":")))
    print(f"{len(frames)} frames, {s.frames[-1].t:.1f} s simulated in {time.time() - t0:.1f} s -> {OUT / 'data.json'}")
    print("max tendon tension %.1f N, max |I| %.1f A" % (max(max(f.info["T"]) for f in s.frames),
                                                       max(abs(f.info["I"]) for f in s.frames)))


if __name__ == "__main__":
    main()
