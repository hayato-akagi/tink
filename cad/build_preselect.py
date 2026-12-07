"""Printable parts of the preselect / commit mechanism (proposal, checkpoint 2 study).
All sizes come from config/*.yaml (writer.preselect, module, writer.geneva).

    python -m cad.build_preselect   -> cad/out/preselect/*.step, *.stl
                                       viz/web/parts/*.json (meshes), viz/web/parts/manifest.json

Frame: z along the forearm (+ toward the wrist), z = 0 at the push-rod plane (face 2);
x toward module 0. Each part is written in its own frame; manifest.json says where it
goes (angle about z, z offset) and how it moves, for viz/web/parts.html.

Concept level: the parts show how the mechanism works and give printable first
shapes. Packaging inside the 20 mm module (fork, lock pin) is tight and is checked in
the checkpoint-2 CAD.
"""
from __future__ import annotations

import base64
import copy
import json
import math
import pathlib

import cadquery as cq
import numpy as np

from orf.geneva import Geneva
from orf.params import load_config
from orf.writer import LatchTrain

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "cad" / "out" / "preselect"
WEB = ROOT / "viz" / "web" / "parts"


def poly(pts):
    return cq.Workplane("XY").polyline([tuple(map(float, p)) for p in pts]).close()


def involute_gear(z, m, width, bore, pa_deg=20.0, backlash=0.1):
    """Involute spur gear (2D profile extruded along z). backlash: thinner teeth [mm]."""
    pa = math.radians(pa_deg)
    rp, ra, rf = m * z / 2, m * z / 2 + m, m * z / 2 - 1.25 * m
    rb = rp * math.cos(pa)
    inv = lambda a: math.tan(a) - a
    tp = math.pi * m / 2 - backlash
    r0 = max(rb, rf)
    rs = np.linspace(r0, ra, 12)
    psi = [tp / (2 * rp) + inv(pa) - inv(math.acos(min(1.0, rb / r))) for r in rs]
    pts = []
    for k in range(z):
        c = 2 * math.pi * k / z
        if rf < rb:
            pts.append((rf * math.cos(c - psi[0]), rf * math.sin(c - psi[0])))
        for r, p in zip(rs, psi):
            pts.append((r * math.cos(c - p), r * math.sin(c - p)))
        for r, p in zip(rs[::-1], psi[::-1]):
            pts.append((r * math.cos(c + p), r * math.sin(c + p)))
        if rf < rb:
            pts.append((rf * math.cos(c + psi[0]), rf * math.sin(c + psi[0])))
    return poly(pts).extrude(width).faces(">Z").workplane().hole(bore)


def commit_ring(c):
    ps = c["writer"]["preselect"]
    rg = ps["ring"]
    angs = c["forearm"]["angles"]["modules"]
    v0, v1, v2, v3 = rg["valley_deg"]
    t = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    r = np.full(t.size, rg["r_outer"])
    for a in angs:
        d = np.degrees(np.angle(np.exp(1j * (math.radians(a) - t))))
        h = np.clip(np.minimum((d - v0) / (v1 - v0), (v3 - d) / (v3 - v2)), 0, 1)
        r = np.minimum(r, rg["r_outer"] - rg["valley_depth"] * h)
    z0, z1 = rg["z"]
    ring = poly(np.stack([r * np.cos(t), r * np.sin(t)], 1)).extrude(z1 - z0)
    ring = ring.cut(cq.Workplane("XY").circle(rg["r_inner"]).extrude(z1 - z0))
    dp = rg["drive_pin"]
    for a in angs:                                    # holes for the steel drive pins (press fit)
        ap = math.radians(a + 180 / len(angs) + dp["offset_deg"])
        ring = ring.cut(cq.Workplane("XY").center(dp["radius"] * math.cos(ap), dp["radius"] * math.sin(ap))
                        .circle(dp["diameter"] / 2 - 0.05).extrude(z1 - z0))
    # spring tab (return torsion spring hooks here)
    ring = ring.union(cq.Workplane("XY").center(0, -(rg["r_inner"] + rg["r_outer"]) / 2)     # wrist side: the push
                      .rect(1.6, rg["r_outer"] - rg["r_inner"]).extrude(1.5).translate((0, 0, z1 - z0)))  # rod sweeps the other
    return ring.translate((0, 0, z0))


def drive_pins(c):
    ps = c["writer"]["preselect"]
    rg, dp = ps["ring"], ps["ring"]["drive_pin"]
    angs = c["forearm"]["angles"]["modules"]
    z0, z1 = rg["z"]
    w = None
    for a in angs:
        ap = math.radians(a + 180 / len(angs) + dp["offset_deg"])
        p = (cq.Workplane("XY").center(dp["radius"] * math.cos(ap), dp["radius"] * math.sin(ap))
             .circle(dp["diameter"] / 2).extrude(z1 - (-1.2)).translate((0, 0, -1.2)))
        w = p if w is None else w.union(p)
    return w


def plunger(c):
    """Local frame: u (radial) = x, v (tangential, toward the ring's + turn) = y."""
    pp = c["writer"]["preselect"]["plunger"]
    u0, L, wd, th = pp["rest"], 6.0, pp["width"], 3.0
    bar = cq.Workplane("XY").center(u0 + L / 2, 0).rect(L, wd).extrude(th).translate((0, 0, -th / 2))
    line = pp["wing_line"]                             # u + v = line
    wing = poly([(u0, wd / 2), (line - wd / 2, wd / 2), (u0, line - u0)]).extrude(th).translate((0, 0, -th / 2))
    # guide slot on the far end (rides on a pin of the bulkhead)
    body = bar.union(wing)
    body = body.cut(cq.Workplane("XY").center(u0 + L - 1.8, 0).slot2D(2.6, 1.1, 0).extrude(th).translate((0, 0, -th / 2)))
    return body


def lock_pin(c):
    """Local: u = x (radial). Locked position: inner tip on the ring's outer edge."""
    ps = c["writer"]["preselect"]
    rg, a = ps["ring"], ps["lock_pin"]["size"]
    u0 = rg["r_outer"] + 0.1
    L = (c["module"]["center_radius"] - (c["module"]["diameter"] / 2 - 1.3) + ps["fork_notch_depth"]) - u0
    pin = cq.Workplane("XY").center(u0 + L / 2, 0).rect(L, a).extrude(a).translate((0, 0, -a / 2))
    pin = pin.edges("|Z").fillet(0.3)
    collar = cq.Workplane("XY").center(u0 + 0.6, 0).rect(1.2, a + 1.6).extrude(a).translate((0, 0, -a / 2))
    return pin.union(collar), u0, L


def fork(c, lt):
    """Shift fork with the two lock notches (inner face) and the spring tab. Local frame:
    module axis at the origin, x toward the module's outside (away from the forearm axis),
    z along the forearm. OFF position (case dogs) at z offset 0; ON = -s_travel."""
    ps = c["writer"]["preselect"]
    rr = c["module"]["diameter"] / 2 - 1.3            # inner face of the fork block (module-local radius)
    t, w = 1.4, 3.0
    zl = ps["ring"]["z"]
    zc = 0.5 * (zl[0] + zl[1])
    z_lo, z_hi = -10.5, zc + lt.s_travel + 2.0
    blk = cq.Workplane("XY").center(-rr + t / 2, 0).rect(t, w).extrude(z_hi - z_lo).translate((0, 0, z_lo))
    nd = ps["fork_notch_depth"]
    for zn in (zc, zc + lt.s_travel):                  # OFF notch faces the lock pin now; ON after -s_travel
        notch = poly([(0, zn - 0.9), (nd, zn - 0.5), (nd, zn + 0.5), (0, zn + 0.9)]).extrude(w)
        notch = notch.translate((0, 0, -w / 2)).rotate((0, 0, 0), (1, 0, 0), 90).translate((-rr - 0.001, 0, 0))
        blk = blk.cut(notch)
    # half ring in the sleeve groove (sleeve centre at z = -6.9)
    arm = (cq.Workplane("XY").circle(7.0).circle(6.2).extrude(1.2).translate((0, 0, -7.5))
           .cut(cq.Workplane("XY").center(4, 0).rect(8, 16).extrude(1.2).translate((0, 0, -7.5))))
    stem = cq.Workplane("XY").center(-(6.6 + rr - t) / 2 - 0.3, 0).rect(rr - 6.2 + 0.6, 2.0).extrude(1.2).translate((0, 0, -7.5))
    tab = cq.Workplane("XY").center(-rr + t / 2, 0).rect(t, w).extrude(1.0).translate((0, 0, z_hi))
    return blk.union(arm).union(stem).union(tab), (z_lo, z_hi)


def selector(c, lt, z_hi):
    """Preselect slider: a cage around the fork's end tab with a spring on each side
    (preselect spring). The bell crank drives it by the pin hole."""
    rr = c["module"]["diameter"] / 2 - 1.3
    t, w = 1.4, 3.0
    z0 = z_hi - 1.6
    cage = cq.Workplane("XY").center(-rr + t / 2, 0).rect(t, w + 2.2).extrude(5.0).translate((0, 0, z0))
    cage = cage.cut(cq.Workplane("XY").center(-rr + t / 2, 0).rect(t, w + 0.2).extrude(3.4).translate((0, 0, z0 + 0.4)))
    ear = cq.Workplane("XY").center(-rr + t / 2, 0).rect(t, 2.4).extrude(2.4).translate((0, 0, z0 + 5.0))
    ear = ear.cut(cq.Workplane("YZ").center(0, z0 + 6.2).circle(0.55).extrude(4).translate((-rr - 1, 0, 0)))
    return cage.union(ear)


def star8(c):
    g = copy.deepcopy(c["writer"]["geneva"])
    g.update(c["writer"]["preselect"]["geneva"])
    G = Geneva.from_config(g)
    from orf import shapes
    outer, holes = shapes.star(G, 1.0, 0.0, g["star_bore"] / 2)
    w = poly(outer[::2]).extrude(g["star_thickness"])
    return w.faces(">Z").workplane().hole(g["star_bore"]), G


def driver8(c, G):
    """Crank arm with the pin hole + lock disc with its relief (driver frame: centre at
    the origin, pin toward -x at theta = 0)."""
    g = copy.deepcopy(c["writer"]["geneva"])
    g.update(c["writer"]["preselect"]["geneva"])
    need, _, _ = G.relief()
    a = G.a
    arm = cq.Workplane("XY").center(-a / 2, 0).rect(a + 5.4, 5.4).extrude(g["crank_thickness"])
    arm = arm.edges("|Z").fillet(2.0)
    arm = arm.cut(cq.Workplane("XY").center(-a, 0).circle(g["pin_mount_options"][g["pin_mount"]]["hole_diameter"] / 2)
                  .extrude(g["crank_thickness"]))
    t = np.linspace(need, 2 * math.pi - need, 80) + math.pi
    disc = poly(np.vstack([[0, 0], np.stack([G.r_lock * np.cos(t), G.r_lock * np.sin(t)], 1)])).extrude(4.0)
    disc = disc.translate((0, 0, g["crank_thickness"]))
    hub = arm.union(disc).faces(">Z").workplane().hole(3.0)
    return hub


def export(name, w, rgba, place, move=None, note=""):
    OUT.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(w, str(OUT / f"{name}.step"))
    cq.exporters.export(w, str(OUT / f"{name}.stl"), tolerance=0.02, angularTolerance=0.2)
    tmp = OUT / f"_{name}_web.stl"                      # the page gets the triangles as base64 float32 in JSON
    cq.exporters.export(w, str(tmp), tolerance=0.03, angularTolerance=0.3)
    raw = tmp.read_bytes()
    tmp.unlink()
    n = int.from_bytes(raw[80:84], "little")
    tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    (WEB / f"{name}.json").write_text(json.dumps(dict(tri=n, pos=base64.b64encode(tri["v"].astype("<f4").tobytes()).decode())))
    bb = w.val().BoundingBox()
    return dict(name=name, file=f"parts/{name}.json", rgba=rgba, place=place, move=move or {}, note=note,
                size_mm=[round(bb.xlen, 1), round(bb.ylen, 1), round(bb.zlen, 1)])


def main():
    c = load_config()
    lt = LatchTrain.from_config(c["module"])
    ps = c["writer"]["preselect"]
    angs = c["forearm"]["angles"]["modules"]
    rc = c["module"]["center_radius"]
    PINK, BLUE, GREY, ORANGE = [0.85, 0.2, 0.75, 1], [0.15, 0.35, 0.9, 1], [0.6, 0.62, 0.66, 1], [0.95, 0.55, 0.15, 1]
    parts = []
    parts.append(export("commit_ring", commit_ring(c), PINK, [dict(angle=0, z=0)], dict(kind="ring"),
                        "反映リング。PETG。内側はターレットのカップとすきま0.9 mm。戻しばねは下のつめに掛ける"))
    parts.append(export("drive_pins", drive_pins(c), [0.75, 0.75, 0.78, 1], [dict(angle=0, z=0)], dict(kind="ring"),
                        "リングのピン 4本（φ1.5×5.2 の鋼の平行ピン。クラッチの爪と同じもの）。プランジャの斜面が押す"))
    pl = plunger(c)
    parts.append(export("commit_plunger", pl, PINK,
                        [dict(angle=a + 180 / len(angs), z=0) for a in angs], dict(kind="plunger"),
                        "反映プランジャ ×4（モジュールの間）。押し棒が外へ押すと、斜面がピンを押してリングを回す"))
    lp, u0, L = lock_pin(c)
    parts.append(export("lock_pin", lp, [0.95, 0.75, 0.1, 1],
                        [dict(angle=a, z=0.5 * sum(ps["ring"]["z"])) for a in angs],
                        dict(kind="lockpin", drop=ps["ring"]["valley_depth"]),
                        "ロックピン ×4。リングの外周で外へ押され、フォークの溝に入る。リングの谷に来ると落ちて外れる"))
    fk, (z_lo, z_hi) = fork(c, lt)
    parts.append(export("shift_fork", fk, [0.35, 0.36, 0.4, 1],
                        [dict(angle=a, z=0, module=True) for a in angs], dict(kind="fork", travel=lt.s_travel),
                        "シフトフォーク ×4（仕様のフォークに、ロックの溝2つと予約ばねのつめを足したもの）"))
    parts.append(export("preselect_slider", selector(c, lt, z_hi), BLUE,
                        [dict(angle=a, z=0, module=True) for a in angs], dict(kind="selector", travel=lt.s_travel),
                        "予約スライダ ×4。ハートカムのラッチがベルクランクで動かす。フォークのつめを両側のばねで押す"))
    st, G = star8(c)
    parts.append(export("geneva8_star", st, BLUE, [dict(angle=0, z=0, face1=True)], dict(kind="star"),
                        f"8溝の十字車（ターレット）。半径 {G.b:.1f}、ピン円 {G.a:.2f}、ロックのガタ ±{math.degrees(G.lock_play()):.1f}°"))
    parts.append(export("geneva8_driver", driver8(c, G), [0.3, 0.45, 0.85, 1],
                        [dict(angle=c["forearm"]["angles"]["driver"], z=0, face1=True, at=G.C)], dict(kind="driver"),
                        "駆動車：クランク（ピン φ3）とロック円盤（逃げつき）"))
    g12 = ps["gears_G1G2"]
    parts.append(export("gear_G1_36T", involute_gear(g12["teeth_G1"], g12["module"], 5.0, 6.5), BLUE,
                        [dict(angle=0, z=-6, face1=True)], dict(kind="g1"),
                        f"G1 {g12['teeth_G1']}歯 m{g12['module']}（モーター軸、ワンウェイA φ6.5 の穴）"))
    parts.append(export("gear_G2_12T", involute_gear(g12["teeth_G2"], g12["module"], 5.0, 3.0), BLUE,
                        [dict(angle=c["forearm"]["angles"]["driver"], z=-6, face1=True, at=G.C)], dict(kind="g2"),
                        f"G2 {g12['teeth_G2']}歯（駆動車の軸）。3:1 の増速。0.2 mm ノズルで"))
    pp = ps["plunger"]
    man = dict(
        parts=parts,
        geometry=dict(module_angles=angs, center_radius=rc, module_diameter=c["module"]["diameter"],
                      ring=ps["ring"], plunger=pp, lock_u0=u0, lock_len=L, s_travel=lt.s_travel,
                      stroke_to_ring_deg=pp["stroke_to_ring_deg"], commit_stroke=pp["needed"] - pp["rest"],
                      max_stroke=pp["bottom"] - pp["rest"], sleeve_z=[-10.0, -3.8], fork_z=[z_lo, z_hi],
                      geneva_C=G.C, driver_angle=c["forearm"]["angles"]["driver"],
                      turret_cup=[c["writer"]["turret"]["cup_inner"], c["writer"]["turret"]["cup_outer"]],
                      button=[c["module"]["latch"]["button_off"], c["module"]["latch"]["button_on"]]))
    (WEB / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    for p in parts:
        print(f"{p['name']:18s} {p['size_mm']}")
    print("->", OUT, "and", WEB)


if __name__ == "__main__":
    main()
