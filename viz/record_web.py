"""Run the demo program (spec 6.4) on the stage-A MuJoCo model and write it for the
browser viewer.

Usage: python -m viz.record_web              -> viz/web/data.json（案1・案2 は config の既定）
       python -m viz.record_web --plain      -> viz/web/data_plain.json（案1・案2 なし）
       python -m viz.record_web --preselect  -> viz/web/data_preselect.json（予約・一斉反映の機構）
       python -m viz.record_web --all        -> 3つとも
Then:  python -m http.server 8772 --bind 127.0.0.1 -d viz/web   and open http://localhost:8772
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import time

import mujoco
import numpy as np

from orf.params import load_config
from orf.sim import RevolverSim

OUT = pathlib.Path(__file__).resolve().parent / "web"
GEOM_TYPES = {int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
              int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder", int(mujoco.mjtGeom.mjGEOM_BOX): "box"}


def program(s: RevolverSim):
    """The demo. Each entry is a label shown in the viewer. Joint goals are on the
    case-dog grid (18.75 deg at the joint with N2 = 1); other values are rounded to it."""
    P = []

    def step(label, fn):
        P.append(label)
        s.phase = label
        t0 = s.t
        fn()
        s.phase_log = getattr(s, "phase_log", []) + [(label, s.t - t0, np.degrees(s.q()).round(1).tolist())]

    # then= / prestage(): hints for the preselect mechanism (what the next step starts with, so
    # that it can be staged while this one runs). They do nothing with the spec's direct latch.
    def wait_staging(T, on):
        s.prestage(on)
        s.run_for(T)

    step("待機（全部OFF）", lambda: wait_staging(0.5, {"MCP"}))
    step("書き込みの例：MCP を ON（逆転でノック）", lambda: s.write({"MCP"}))
    step("MCP だけ動かす：動力モーター正転", lambda: (s.prestage(set()), s.run_until(+1, {"MCP": 37.5})))
    step("MCP だけ動かす：動力モーター逆転", lambda: s.run_until(-1, {"MCP": 0}))
    step("書き込みの例：MCP を OFF", lambda: s.write(set()))
    step("グー：曲げる（ON → 駆動 → 着いた関節から OFF）",
         lambda: s.move_to({"MCP": 75, "PIP": 75, "DIP": 56.25}, then={"MCP", "PIP", "DIP"}))
    step("グー", lambda: s.run_for(0.4))
    step("パー：伸ばす", lambda: s.move_to({"MCP": 0, "PIP": 0, "DIP": 0}, then={"ABD"}))
    step("パー：広げる（ABD）", lambda: s.move_to({"ABD": 18.75}, then={"MCP"}))
    step("パー", lambda: s.run_for(0.4))
    step("指さし", lambda: s.move_to({"ABD": 0, "MCP": 18.75}, then={"PIP", "DIP"}))
    step("手招き：PIP・DIP を ON", lambda: s.write({"PIP", "DIP"}))
    step("手招き：動力モーターの正転・逆転だけで往復",
         lambda: s.reciprocate(["PIP", "DIP"], {"PIP": 0, "DIP": 0}, {"PIP": 75, "DIP": 56.25}, cycles=3, lead="PIP"))
    step("手招き：OFF", lambda: s.write(set()))
    step("トントン：MCP の小さく速い往復",
         lambda: s.reciprocate(["MCP"], {"MCP": 0}, {"MCP": 37.5}, cycles=4))
    step("トントン：OFF", lambda: s.write(set()))
    step("左右に振る：ABD の往復",
         lambda: s.reciprocate(["ABD"], {"ABD": -18.75}, {"ABD": 18.75}, cycles=3))
    step("左右に振る：まっすぐに戻す", lambda: s.move_to({"ABD": 0, "MCP": 0}, then={"MCP", "PIP", "DIP"}))
    step("保持の準備：軽く曲げる", lambda: s.move_to({"MCP": 37.5, "PIP": 37.5, "DIP": 18.75}))
    F = s.cfg["sim"]["fingertip_load"]
    step(f"保持：全部OFF、指先に {F:g} N（モーターは止まったまま）",
         lambda: s.hold_with_load(F, then={"MCP", "PIP", "DIP"}))
    step("おわり：まっすぐに戻す", lambda: s.move_to({"MCP": 0, "PIP": 0, "DIP": 0}))
    step("おわり", lambda: s.run_for(0.5))
    return P


def program_preselect(s: RevolverSim, sp: float = 0.35):
    """Demo for the preselect mechanism: the writer stages the next state while the
    finger moves (or goes back and forth), and one commit switches the clutches when the
    motion ends. Moves at sp of the normal speed so that a staging fits in one move."""
    P = []

    def step(label, fn):
        P.append(label)
        s.phase = label
        t0 = s.t
        fn()
        s.phase_log = getattr(s, "phase_log", []) + [(label, s.t - t0, np.degrees(s.q()).round(1).tolist())]

    def wait_staging(T, on):
        s.prestage(on)
        s.run_for(T)

    Z = {"MCP": 0, "PIP": 0, "DIP": 0}
    step("待機：止まっている間に、次（MCP・PIP・DIP を ON）を予約", lambda: wait_staging(1.4, {"MCP", "PIP", "DIP"}))
    step("反映：MCP・PIP・DIP が一度に ON", lambda: s.write({"MCP", "PIP", "DIP"}))
    step("グー：曲げながら、着く関節の OFF と次の ON を予約", lambda: s.move_to({"MCP": 75, "PIP": 75, "DIP": 56.25}, speed=sp, then={"MCP", "PIP", "DIP"}))
    step("グー", lambda: s.run_for(0.4))
    step("パー：伸ばしながら、次（ABD）を予約", lambda: s.move_to(Z, speed=sp, then={"ABD"}))
    step("パー：広げながら、次（PIP・DIP）を予約", lambda: s.move_to({"ABD": 18.75}, speed=sp, then={"PIP", "DIP"}))
    step("手招き：往復の間に、次（MCP）を予約", lambda: s.reciprocate(["PIP", "DIP"], {"PIP": 0, "DIP": 0}, {"PIP": 75, "DIP": 56.25}, cycles=3, lead="PIP", then={"MCP"}))
    step("トントン：往復の間に、次（ABD）を予約", lambda: s.reciprocate(["MCP"], {"MCP": 0}, {"MCP": 37.5}, cycles=4, then={"ABD"}))
    step("左右に振る：往復の間に、次（4関節すべて ON）を予約", lambda: s.reciprocate(["ABD"], {"ABD": -18.75}, {"ABD": 18.75}, cycles=3, then={"ABD", "MCP", "PIP", "DIP"}))
    step("まっすぐに戻しながら軽く曲げる（4関節いっしょ）", lambda: s.move_to({"ABD": 0, "MCP": 37.5, "PIP": 37.5, "DIP": 18.75}, speed=sp))
    F = s.cfg["sim"]["fingertip_load"]
    step(f"保持：全部OFF、指先に {F:g} N。その間に次（MCP・PIP・DIP）を予約", lambda: s.hold_with_load(F, then={"MCP", "PIP", "DIP"}))
    step("おわり：まっすぐに戻す", lambda: s.move_to(Z, speed=sp))
    step("おわり", lambda: s.run_for(0.5))
    return P


def r(a, n):
    return np.round(np.asarray(a, dtype=float), n).ravel().tolist()


def qi(a, scale=1e4):
    """Integers (x 1e4: 0.1 mm, 1e-4 of a quaternion) keep the file small."""
    return np.round(np.asarray(a, dtype=float) * scale).astype(int).ravel().tolist()


# the simple stand-ins that the exact CAD parts (viz/web/parts/*.json) replace in the replay
CAD_HIDE_GEOMS = ("modcase_", "casedog_", "indog_", "sleeve_", "slvmark_", "button_", "crankA_", "crankB_",
                  "plunger_", "plungerlug_", "pushrod", "bulkhead", "outshaft_", "inshaft_", "drum_", "drummark_",
                  "palm", "yoke_g", "prox_g", "mid_g", "dist_g", "wristplate")
CAD_HIDE_SHAPES = ("commitring", "cam", "cup", "ringgear", "pinion", "input_0", "input_1", "input_2", "input_3")


def finger_section() -> dict:
    """The finger's exact parts (cad/build_finger.py): each drawn in its MuJoCo body's frame (mm)."""
    from cad.build_finger import COLORS, PARTS
    return dict(dir="finger/", parts=[dict(name=n, body=b, rgba=[*map(float, COLORS[n][0]), float(COLORS[n][1])]) for n, b in PARTS.items()])


def cad_section(s: RevolverSim) -> dict:
    """Pose of every exact part (cad/build_preselect.py) in every recorded frame, from the
    simulation's own state. Part frame -> sim: (X, Y, Z) mm -> (y, z, x) m, Z = 0 at x0."""
    import base64
    from orf.preselect_mech import JOINED, instance_list, poses, springs, state_from_sim, tendon_spec
    M = s.mech
    inst = [i for i in instance_list(M) if i[0] != "housing"]          # the forearm shell is the sim's casing
    states = [state_from_sim(M, f.info["pm"]) for f in s.frames]
    P = [poses(M, st) for st in states]
    names = [i[0] for i in inst]
    arr = np.array([[P[k][n] for n in names] for k in range(len(P))], np.float32)
    moving = [i for i in range(len(names)) if np.ptp(arr[:, i], axis=0).max() > 1e-6]
    still = [i for i in range(len(names)) if i not in set(moving)]
    spr = np.array([springs(M, st) for st in states], np.float32)
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, "<f4").tobytes()).decode()
    xc_f2 = 0.5 * sum(s.meta["layers"]["f2"])
    return dict(x0=round(xc_f2 + 0.004, 6), parts=sorted({i[1] for i in inst}),
                instances=[dict(name=n, part=p_, rgba=[*map(float, c), float(a)], group=g) for n, p_, _, c, a, g in inst],
                movers=[names[i] for i in moving], pose=b64(arr[:, moving]),
                fixed={names[i]: [round(float(v), 4) for v in arr[0, i]] for i in still},
                springs=b64(spr), n_springs=int(spr.shape[1]), joined=[list(j) for j in JOINED],
                tendons=tendon_spec(M), finger=finger_section(), hide_geoms=list(CAD_HIDE_GEOMS), hide_shapes=list(CAD_HIDE_SHAPES),
                ring=[round(st["th"], 2) for st in states], drop=[round(M.drop(st["th"]), 3) for st in states])


def main(fps: int = 30, pipeline: bool | None = None, out: str = "data.json", mechanism: str | None = None,
         prog=None):
    t0 = time.time()
    cfg = copy.deepcopy(load_config())
    if mechanism:
        cfg["sim"]["writer"]["mechanism"] = mechanism
    s = RevolverSim(cfg, record_fps=fps)
    if pipeline is not None:                              # 案1・案2 を切り替える（None は config の既定）
        s.set_pipeline(index_ahead=pipeline, press_hold=pipeline, stage_ahead=pipeline)
    phases = (prog or program)(s)
    t_sim = time.time() - t0
    m, meta = s.m, s.meta
    geoms = []
    for g in range(m.ngeom):
        typ = GEOM_TYPES.get(int(m.geom_type[g]))
        if typ is None or m.geom_rgba[g, 3] == 0:
            continue
        geoms.append(dict(name=m.geom(g).name, type=typ, body=int(m.geom_bodyid[g]), size=r(m.geom_size[g], 5),
                          pos=r(m.geom_pos[g], 5), quat=r(m.geom_quat[g], 5), rgba=r(m.geom_rgba[g], 3),
                          group=int(m.geom_group[g])))
    shapes = []
    for sh in meta["shapes"]:
        shapes.append(dict(sh, body=int(m.body(sh["body"]).id)))
    # only bodies that carry something to draw; positions only for those that move
    used = sorted({g["body"] for g in geoms if g["body"] > 0} | {sh["body"] for sh in shapes})
    P = np.array([f.xpos[used] for f in s.frames])
    Q = np.array([f.xquat[used] for f in s.frames])
    moves = [bool(np.ptp(P[:, i], axis=0).max() > 1e-6) for i in range(len(used))]
    spins = [bool(np.ptp(Q[:, i], axis=0).max() > 1e-6) for i in range(len(used))]
    pidx = [i for i, v in enumerate(moves) if v]
    qidx = [i for i, v in enumerate(spins) if v]
    frames = []
    for k, f in enumerate(s.frames):
        I = f.info
        frames.append(dict(t=round(f.t, 3), p=qi(P[k, pidx]), q=qi(Q[k, qidx]),
                           ten=[qi(w) for w in f.tendons],
                           rpm=round(I["rpm"], 0), V=round(I["V"], 2), I=round(I["I"], 2),
                           ja=r(I["q"], 1), T=r(I["T"], 1), la=I["latch"], md=I["mode"],
                           wd=I["wdir"], nf=I["nf"], nr=I["nr"], tu=I["tur"], ph=I["ph"], wr=I["wr"], F=round(I["F"], 2),
                           **(dict(st=I["st"], nc=I["nc"], sa=I["sta"]) if s.pre else {})))
    sim = s.cfg["sim"]
    m_out = dict(
        fps=fps, scale=1e4, n=s.n, joints=s.names, bodies=[m.body(b).name for b in used], body_ids=used,
        pos0=r(P[0], 5), quat0=r(Q[0], 4), pidx=pidx, qidx=qidx,
        tendons=[m.tendon(i).name for i in range(m.ntendon)], phases=phases, duration=s.frames[-1].t,
        events=[(round(t, 3), j, e) for t, j, e in s.events], module_angles=meta["module_angles"],
        x_layers={k: [round(a, 5), round(b, 5)] for k, (a, b) in meta["layers"].items()},
        N=meta["N"], N2=meta["N2"], G_mr=round(meta["G_mr"], 1), r_drum=meta["r_drum"], r_joint=meta["r_joint"],
        k_tendon=meta["k_tendon"], motor=s.mot.name, step_deg=round(math.degrees(s.pitch / s.out_per_joint), 2),
        load=sim["fingertip_load"], range=s.cfg["finger"]["range_deg"],
        writer_ratio=s.writer_ratio, pipeline=dict(index_ahead=s.index_ahead, press_hold=s.press_hold,
                                                   stage_ahead=s.stage_ahead if s.pre else None),
        knocks=s.n_rev, index_turns=s.n_fwd, mechanism="preselect" if s.pre else "direct",
        stations=s.S, commits=s.n_commit, early_commits=s.early_commit, g12=s.g12,
        wait_writer_s=round(sum(s.record_dt for f in s.frames if abs(f.info["rpm"]) < 20 and f.info["wdir"] != 0), 2),
        write_while_moving_s=round(sum(s.record_dt for f in s.frames if abs(f.info["rpm"]) >= 20 and f.info["wdir"] != 0), 2),
        program="preselect" if prog is program_preselect else "spec")
    cad = cad_section(s) if s.pre else None
    OUT.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(dict(meta=m_out, geoms=geoms, shapes=shapes, frames=frames, **({"cad": cad} if cad else {})), ensure_ascii=False,
                     separators=(",", ":"))
    (OUT / out).write_text(txt)
    print(f"{len(frames)} frames, {s.frames[-1].t:.1f} s simulated in {t_sim:.1f} s, "
          f"{len(txt) / 1e6:.1f} MB -> {OUT / out}")
    print("max tendon tension %.1f N, max |I| %.1f A, knocks %d, index turns %d" % (
        max(max(f.info["T"]) for f in s.frames), max(abs(f.info["I"]) for f in s.frames), s.n_rev, s.n_fwd))
    print("final q", np.round(np.degrees(s.q()), 2))


if __name__ == "__main__":
    import sys
    if "--plain" in sys.argv:                             # 案1・案2 なし（仕様6.2の手順どおり）
        main(pipeline=False, out="data_plain.json", mechanism="direct")
    elif "--preselect" in sys.argv:                       # the preselect demo (writes while the finger moves)
        main(pipeline=True, out="data_preselect.json", mechanism="preselect", prog=program_preselect)
    elif "--preselect-program-direct" in sys.argv:        # the same demo on the spec's latch, for comparison
        main(pipeline=True, out="data_preselect_direct.json", mechanism="direct", prog=program_preselect)
    elif "--all" in sys.argv:
        main(pipeline=True, out="data.json", mechanism="direct")
        main(pipeline=False, out="data_plain.json", mechanism="direct")
        main(pipeline=True, out="data_preselect.json", mechanism="preselect", prog=program_preselect)
    else:
        main()
