"""Exact printable parts of the finger, built from the same geometry as the simulation's tendons
(orf/finger_mech.py), and an interference check over the joint ranges.

Every part is drawn in its MuJoCo body's frame (mm): palm, wrist plate and the ABD pins in the
world; yoke (+ MCP pin), prox (+ PIP pin), mid (+ DIP pin), dist in theirs. The replay
(viz/web/index.html#preselect) hangs them on the simulated bodies; viz/web/finger.html plays a
demo of the joints with the exact strands.

How the joints stay clear (each flexion joint, axis y; P = proximal body, D = distal):
  - D's lug (|y| <= s: plates of radius lug_r around the pin, and the pulley of radius flange_r in
    the middle) turns inside P, which is cut away around it; P's cheeks (|y| > s + clear, radius
    r_ch) hold the pin and D is cut away around them.
  - the flexion side of both is cut by planes through the axis so that they meet at the joint's
    limit with chamfer_margin_deg to spare: P keeps angles >= 180 - beta, D keeps <= beta,
    beta = (180 - q_max) / 2 - margin.
  - the strands' channels are cut from the exact strand paths at every channel_step_deg (2.5°) of each joint (in
    every body's frame), so every eyelet is a hole on the strand's path. The notch in each pin is
    cut the same way, closer (strand + 0.05): the strand bends over the notch's corner.
Usage: python -m cad.build_finger [--no-check]
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import cadquery as cq
import numpy as np

from orf.finger_mech import FingerMech
from orf.finger_paths import JOINTS, body_poses, finger_model, polyline, set_q
from orf.params import load_config

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cad" / "out" / "finger"
WEB = ROOT / "viz" / "web" / "finger"
RES = ROOT / "results" / "checkpoint2"

# part -> (body, rigid group). Pins move with the body that holds them.
PARTS = {"palm": "world", "wrist_plate": "world", "abd_pin_top": "world", "abd_pin_bottom": "world",
         "yoke": "yoke", "mcp_pin": "yoke", "prox": "prox", "pip_pin": "prox", "mid": "mid", "dip_pin": "mid", "dist": "dist"}
PINS = ("mcp_pin", "pip_pin", "dip_pin")
COLORS = {"palm": ([0.96, 0.95, 0.93], 0.35), "wrist_plate": ([0.70, 0.72, 0.75], 0.5), "abd_pin_top": ([0.55, 0.56, 0.6], 1),
          "abd_pin_bottom": ([0.55, 0.56, 0.6], 1), "yoke": ([0.86, 0.84, 0.80], 1), "mcp_pin": ([0.55, 0.56, 0.6], 1),
          "prox": ([0.97, 0.96, 0.94], 1), "pip_pin": ([0.55, 0.56, 0.6], 1), "mid": ([0.93, 0.92, 0.90], 1),
          "dip_pin": ([0.55, 0.56, 0.6], 1), "dist": ([0.97, 0.96, 0.94], 1)}
NOTES = {
    "palm": "手のひら（中空、PETG）。前の板に曲げ伸ばしの腱6本が ABD の軸を通る穴と、ABD の腱の穴。上下の腕で ABD の軸を持つ",
    "wrist_plate": "手首の板。腱8本の穴が、ガイド滑車から手首へまっすぐ来る線の上にある（シミュレーションの腱の始まり）",
    "abd_pin_top": "ABD の軸（上、鋼 φ3）。軸の線の間は腱が通るので、上下2本に分けてある",
    "abd_pin_bottom": "ABD の軸（下、鋼 φ3）。ABD の滑車の中心",
    "yoke": "ヨーク（ABD で回る）。下に ABD の滑車（半径8）、上に軸受け。MCP のピンを持つほお板。腱の穴：ABD の軸の直後の6つ、MCP をまたぐ腱の4つ",
    "mcp_pin": "MCP のピン（鋼 φ3.4、ヨークに固定）。またぐ腱4本の道に切り欠き：腱は軸の中心を通り、切り欠きの角で曲がる",
    "prox": "基節。MCP の滑車（半径8、溝つき、腱の端の穴2つ）と、またぐ腱の溝のある板。PIP のピンを持つほお板",
    "pip_pin": "PIP のピン（鋼 φ3.4、基節に固定）。DIP の腱2本の切り欠き",
    "mid": "中節。PIP の滑車と、DIP の腱の溝。DIP のピンを持つほお板",
    "dip_pin": "DIP のピン（鋼 φ3.4、中節に固定）",
    "dist": "末節。DIP の滑車",
}


# ---------------------------------------------------------------------- primitives (mm)
def box(x0, x1, y0, y1, z0, z1):
    return cq.Solid.makeBox(x1 - x0, y1 - y0, z1 - z0, cq.Vector(x0, y0, z0))


def cyl_y(cx, cz, r, y0, y1):
    return cq.Solid.makeCylinder(r, y1 - y0, cq.Vector(cx, y0, cz), cq.Vector(0, 1, 0))


def cyl_z(cx, cy, r, z0, z1):
    return cq.Solid.makeCylinder(r, z1 - z0, cq.Vector(cx, cy, z0), cq.Vector(0, 0, 1))


def cyl_x(cy, cz, r, x0, x1):
    return cq.Solid.makeCylinder(r, x1 - x0, cq.Vector(x0, cy, cz), cq.Vector(1, 0, 0))


def wedge_y(cx, cz, a0, a1, R, y0, y1, n=24):
    """Sector of the (x, z) plane about (cx, cz), angles a0..a1 deg (from +x toward +z), as a prism y0..y1."""
    pts = [(cx, cz)] + [(cx + R * math.cos(math.radians(a)), cz + R * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]
    return cq.Workplane("XZ", origin=(0, y1, 0)).polyline(pts).close().extrude(y1 - y0).val()


def U(*s):
    out = s[0]
    for x in s[1:]:
        out = out.fuse(x)
    return out.clean()


def tube_solids(segs, r):
    """Cylinders along segments and spheres at their ends (so bends leave no gaps)."""
    out, seen = [], set()
    for p, q in segs:
        d = q - p
        L = float(np.linalg.norm(d))
        if L > 1e-4:
            out.append(cq.Solid.makeCylinder(r, L, cq.Vector(*p), cq.Vector(*(d / L))))
        for e in (p, q):
            k = tuple(np.round(e, 3))
            if k not in seen:
                seen.add(k)
                out.append(cq.Solid.makeSphere(r, cq.Vector(*e), angleDegrees1=-90, angleDegrees2=90))
    return out


# ---------------------------------------------------------------------- geometry
class Geo:
    def __init__(self, c):
        self.c = c
        self.FM = FingerMech(c)
        f, me = c["finger"], c["finger"]["mech"]
        self.me = me
        self.A, self.L, self.R = self.FM.A, self.FM.L, self.FM.R
        self.clr, self.lug_r, self.fl = me["clear"], me["lug_r"], me["flange_r"]
        self.ph, self.gh, self.sh = me["pulley_half"], me["groove_half"], me["slot_half"]
        self.r_ch = self.lug_r + 0.5
        self.pin_r = me["pin_r"]
        self.groove_bottom = [r - me["strand_r"] - 0.05 for r in self.R]
        lm, lp = me["lanes"]["MCP"], me["lanes"]["PIP"]
        self.lanes = {1: lm, 2: lp, 3: []}
        self.s = {j: (max(abs(y) for y in self.lanes[j]) + self.sh) if self.lanes[j] else self.ph for j in (1, 2, 3)}
        mg = me["chamfer_margin_deg"]
        self.beta = {j: (180 - f["range_deg"][j][1]) / 2 - mg for j in (1, 2, 3)}
        self.seg = me["segments"]

    # ---- a flexion joint, proximal side (axis at (ax, 0, 0) of the body)
    def prox_end(self, b, j, ax, W):
        s, clr = self.s[j], self.clr
        b = b.cut(cyl_y(ax, 0, self.lug_r + clr, -(s + clr), s + clr))
        b = b.cut(cyl_y(ax, 0, self.fl + clr, -(self.ph + clr), self.ph + clr))
        b = b.cut(wedge_y(ax, 0, 0, 180 - self.beta[j], 60, -W - 1, W + 1).cut(cyl_y(ax, 0, self.r_ch, -W - 1, W + 1)))
        # in the slab the wedge goes down to the axis: the distal body (angles <= beta) swings through it
        b = b.cut(wedge_y(ax, 0, 0, 180 - self.beta[j], 60, -(s + clr), s + clr))
        for y0, y1 in ((s + clr, W), (-W, -(s + clr))):
            b = b.fuse(cyl_y(ax, 0, self.r_ch, y0, y1))
        return b.clean()

    # ---- a flexion joint, distal side (axis at the body's origin)
    def dist_start(self, b, j, W):
        s, clr = self.s[j], self.clr
        for y0, y1 in ((s, W + 1), (-W - 1, -s)):
            b = b.cut(cyl_y(0, 0, self.r_ch + clr, y0, y1))
        b = b.cut(wedge_y(0, 0, self.beta[j], 180, 60, -W - 1, W + 1))
        b = b.fuse(cyl_y(0, 0, self.lug_r, -s, s)).fuse(cyl_y(0, 0, self.fl, -self.ph, self.ph))
        # groove, lanes of the crossing strands, pin bore, the strands' end holes
        gb = self.groove_bottom[j]
        b = b.cut(cyl_y(0, 0, self.fl + 1, -self.gh, self.gh).cut(cyl_y(0, 0, gb, -self.gh, self.gh)))
        for y in self.lanes[j]:
            b = b.cut(cyl_y(0, 0, self.lug_r + 0.5, y - self.sh, y + self.sh))
        b = b.cut(cyl_y(0, 0, self.pin_r + 0.05, -s - 0.01, s + 0.01))
        for tag in ("t", "b"):
            a = math.radians(self.FM.anchor_deg(j, tag))
            d = cq.Vector(math.cos(a), 0, math.sin(a))
            b = b.cut(cq.Solid.makeCylinder(0.35, self.fl + 0.5 - 5.6, d * 5.6, d))
        return b.clean()

    def pin(self, ax, W):
        return cyl_y(ax, 0, self.pin_r, -W, W)

    # ---- parts before the channels
    def raw(self):
        A, L, me, sg = self.A, self.L, self.me, self.seg
        ab = me["abd"]
        P = {}
        Wp, Wm, Wd = sg["prox"]["W"], sg["mid"]["W"], sg["dist"]["W"]
        # yoke ------------------------------------------------------------------------------
        Hy, s1 = sg["yoke"]["H"], self.s[1]
        zA, pr = self.FM.zA, ab["pulley_half"]
        bz0, bz1 = ab["boss_z"]
        block = box(1.5, A - 0.15, -Wp, Wp, -Hy, Hy)
        cheeks = [box(1.0, A - 0.15, s1 + self.clr, Wp, zA + pr - 0.1, bz1),
                  box(1.0, A - 0.15, -Wp, -(s1 + self.clr), zA + pr - 0.1, bz1)]
        top = U(cyl_z(0, 0, ab["boss_r"], bz0, bz1), box(1.0, A - 0.15, -Wp, Wp, bz0, bz1))
        bottom = box(0.0, A - 0.15, -Wp, Wp, zA + pr - 0.1, -(self.fl + self.clr))
        pul0 = cyl_z(0, 0, self.fl, zA - pr, zA + pr)
        y = U(block, *cheeks, top, bottom)
        y = self.prox_end(y, 1, A, Wp)
        y = y.fuse(pul0)
        y = y.cut(cyl_z(0, 0, self.fl + 1, zA - self.gh, zA + self.gh).cut(cyl_z(0, 0, self.groove_bottom[0], zA - self.gh, zA + self.gh)))
        for tag in ("t", "b"):
            a = math.radians(self.FM.anchor_deg(0, tag))
            d = cq.Vector(math.cos(a), math.sin(a), 0)
            y = y.cut(cq.Solid.makeCylinder(0.35, self.fl + 0.5 - 5.6, d * 5.6 + cq.Vector(0, 0, zA), d))
        y = y.cut(cyl_z(0, 0, ab["pin_r"] + 0.05, zA - pr - 0.1, zA + pr + 0.1)).cut(cyl_z(0, 0, ab["pin_r"] + 0.05, bz0 - 0.1, bz1 + 0.1))
        y = y.cut(self.pin(A, Wp + 1))
        P["yoke"] = y.clean()
        P["mcp_pin"] = self.pin(A, Wp)
        # prox -----------------------------------------------------------------------------------
        b = box(0.15, L[1] - 0.15, -Wp, Wp, -sg["prox"]["H"], sg["prox"]["H"])
        b = self.dist_start(b, 1, Wp)
        b = self.prox_end(b, 2, L[1], Wp)
        P["prox"] = b.cut(self.pin(L[1], Wp + 1)).clean()
        P["pip_pin"] = self.pin(L[1], Wp)
        # mid ------------------------------------------------------------------------------------
        b = box(0.15, L[2] - 0.15, -Wm, Wm, -sg["mid"]["H"], sg["mid"]["H"])
        b = self.dist_start(b, 2, Wm)
        b = self.prox_end(b, 3, L[2], Wm)
        P["mid"] = b.cut(self.pin(L[2], Wm + 1)).clean()
        P["dip_pin"] = self.pin(L[2], Wm)
        # dist -----------------------------------------------------------------------------------
        Hd = sg["dist"]["H"]
        b = cq.Workplane().box(L[3] - 0.15, 2 * Wd, 2 * Hd, centered=False).translate((0.15, -Wd, -Hd)).edges(">X").fillet(min(Wd, Hd) - 0.5).val()
        b = self.dist_start(b, 3, Wd)
        P["dist"] = b.clean()
        # palm and wrist ----------------------------------------------------------------------
        pm = me["palm"]
        xw = self.FM.x_wrist
        zt, zb = bz1 + self.clr + ab["arm_t"], zA - pr - self.clr - ab["arm_t"]   # top of the top arm, bottom of the bottom arm
        zc, hz = (zt + zb) / 2, (zt - zb) / 2
        yb = pm["base_y"]
        outer = (cq.Workplane("YZ", origin=(xw, 0, 0)).circle(pm["wrist_r"]).workplane(offset=-8 - xw)
                 .center(0, zc).rect(2 * yb, 2 * hz).loft().val())
        w = pm["wall"]
        inner = (cq.Workplane("YZ", origin=(xw - 1, 0, 0)).circle(pm["wrist_r"] - w).workplane(offset=pm["block_x"] - xw + 1)
                 .center(0, zc).rect(2 * (yb - w) * 0.98, 2 * (hz - w) * 0.98).loft().val())
        palm = outer.fuse(box(-8.5, pm["front_x"], -yb, yb, zb, zt)).cut(inner)
        # room for the yoke: around the boss and the pulley (it turns about z)
        palm = palm.cut(cyl_z(0, 0, 8.3, bz0 - 0.4, bz1 + self.clr)).cut(cyl_z(0, 0, self.fl + self.clr, zA - pr - self.clr, -(self.fl + self.clr) + 0.3))
        arm_w = 4.0
        palm = palm.fuse(box(pm["front_x"] - 0.5, 3.5, -arm_w, arm_w, bz1 + self.clr, zt))
        palm = palm.fuse(box(pm["front_x"] - 0.5, 3.5, -arm_w, arm_w, zb, zA - pr - self.clr))
        palm = palm.cut(cyl_z(0, 0, ab["pin_r"], zb - 1, zt + 1))
        P["palm"] = palm.clean()
        P["abd_pin_top"] = cyl_z(0, 0, ab["pin_r"], bz0 + 0.3, zt)
        P["abd_pin_bottom"] = cyl_z(0, 0, ab["pin_r"], zb, zA + pr - 0.2)
        P["wrist_plate"] = cyl_x(0, 0, 36.5, xw - 1.7, xw)
        return P


# ---------------------------------------------------------------------- strand sweeps
def sweeps(c, step=2.5, offset=0.0):
    """Joint configurations: each joint alone over its range (the others at 0)."""
    out = []
    for n, (lo, hi) in zip(JOINTS, c["finger"]["range_deg"]):
        for v in np.arange(lo + offset, hi + 1e-9, step):
            out.append({n: float(v)})
    return out


def grid(c, k=3):
    import itertools
    vals = [np.linspace(lo, hi, k) for lo, hi in c["finger"]["range_deg"]]
    return [dict(zip(JOINTS, map(float, v))) for v in itertools.product(*vals)]


def strand_segments(M, D, configs, x_min):
    """{body: [(p, q) in the body frame, mm]} of every strand piece in every configuration (rounded, unique)."""
    segs = {b: {} for b in PARTS.values()}
    for q in configs:
        set_q(M, D, q)
        bp = body_poses(M, D)
        for i in range(M.ntendon):
            pts = polyline(M, D, i) * 1e3
            for p, r in zip(pts[:-1], pts[1:]):
                if max(p[0], r[0]) < x_min:
                    continue
                for b, (x, Rm) in bp.items():
                    if b not in segs:
                        continue
                    a, e = (p - x) @ Rm, (r - x) @ Rm
                    segs[b][(tuple(np.round(a, 3)), tuple(np.round(e, 3)))] = (a, e)
    return {b: list(v.values()) for b, v in segs.items()}


def _seg_dist_pts(X, P, Q):
    """Distances from points X (n,3) to segments P-Q (k,3): (n, k)."""
    d = Q - P
    L2 = np.maximum((d * d).sum(1), 1e-12)
    t = np.clip(((X[:, None, :] - P[None]) * d[None]).sum(2) / L2[None], 0, 1)
    return np.linalg.norm(X[:, None, :] - (P[None] + t[..., None] * d[None]), axis=2)


def prune(segs, tol=0.03, ns=5):
    """Drop segments whose points all lie within tol of a segment already kept (the channels of nearby
    configurations overlap almost completely; cutting thousands of near-coincident tubes stalls OCCT)."""
    segs = sorted(segs, key=lambda s: -float(np.linalg.norm(s[1] - s[0])))
    s_ = np.linspace(0, 1, ns)[:, None]
    P, Q, keep = np.zeros((0, 3)), np.zeros((0, 3)), []
    for p, q in segs:
        X = p + s_ * (q - p)
        if len(keep) and np.all(_seg_dist_pts(X, P, Q).min(1) < tol):
            continue
        keep.append((p, q))
        P, Q = np.vstack([P, p]), np.vstack([Q, q])
    return keep


def _main_solid(sh):
    """The largest solid of sh (the channels can leave slivers between neighbouring tubes)."""
    import cadquery as cq
    so = sh.Solids()
    return so[0] if len(so) == 1 else max(so, key=lambda x: x.Volume())


def _cleared(sh, tools):
    """True if no tool's centre (a point on the strand's centreline) is inside sh."""
    return not any(sh.isInside(c, 1e-4) for c in _centres(tools))


def _centres(tools):
    """Each tool's centre, if it lies in the tool (tubes and spheres; not always for the pins' planar cuts)."""
    out = []
    for t in tools:
        c = t.Center()
        if t.isInside(c, 1e-4):
            out.append(c)
    return out


def _cut_checked(sh, tools, log):
    """sh minus tools; a boolean that fails, eats more than the tools' volume or leaves material at a tool's centre
    (OCCT can return a valid shape with the cut missing) is split and retried, a single failing tube is retried a
    little thicker or shifted, and otherwise skipped (logged)."""
    v0 = sh.Volume()
    tv = sum(t.Volume() for t in tools)
    try:
        out = _main_solid(sh.cut(*tools))
        ok = out.isValid() and v0 - tv - 0.05 <= out.Volume() <= v0 + 1e-6 and _cleared(out, tools)
    except Exception:
        ok = False
    if ok:
        return out
    if len(tools) > 1:
        h = len(tools) // 2
        return _cut_checked(_cut_checked(sh, tools[:h], log), tools[h:], log)
    import cadquery as cq
    t = tools[0]
    c = t.Center()
    tries = [t.translate(-c).scale(k).translate(c) for k in (1.01, 0.99)]
    for e in (0.01, 0.03):                                # well inside the clearance (0.15)
        tries += [t.translate(cq.Vector(*v)) for v in e * np.vstack([np.eye(3), -np.eye(3)])]
    for tt in tries:
        try:
            out = _main_solid(sh.cut(tt))
            if out.isValid() and v0 - tt.Volume() - 0.05 <= out.Volume() <= v0 + 1e-6 and _cleared(out, [tt]):
                return out
        except Exception:
            pass
    log.append([round(x, 3) for x in t.Center().toTuple()])
    return sh


def _stadium(a, b, r):
    """2D face (x-z plane, y=0) of the segment a-b (x, z) widened by r."""
    import cadquery as cq
    d = np.asarray(b, float) - np.asarray(a, float)
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return cq.Face.makeFromWires(cq.Wire.makeCircle(r, cq.Vector(a[0], 0, a[1]), cq.Vector(0, 1, 0)))
    t, nrm = d / L, np.array([-d[1], d[0]]) / L
    p1, p2 = np.asarray(a) + r * nrm, np.asarray(b) + r * nrm
    p3, p4 = np.asarray(b) - r * nrm, np.asarray(a) - r * nrm
    V = lambda q: cq.Vector(q[0], 0, q[1])
    w = cq.Wire.assembleEdges([
        cq.Edge.makeLine(V(p1), V(p2)), cq.Edge.makeThreePointArc(V(p2), V(np.asarray(b) + r * t), V(p3)),
        cq.Edge.makeLine(V(p3), V(p4)), cq.Edge.makeThreePointArc(V(p4), V(np.asarray(a) - r * t), V(p1))])
    return cq.Face.makeFromWires(w)


def _planar_tools(segs, r, y_tol=1e-3):
    """The strands that run in a plane y = const (the lanes through a pin's notch): per plane, the union of the
    pieces widened by r in that plane, extruded to +-r in y. Returns (tools, the pieces that are not planar)."""
    import cadquery as cq
    lanes, rest = {}, []
    for p, q in segs:
        if abs(p[1] - q[1]) < y_tol:
            lanes.setdefault(round(float(p[1]), 3), []).append(((p[0], p[2]), (q[0], q[2])))
        else:
            rest.append((p, q))
    tools = []
    for y, pcs in lanes.items():
        fs = [_stadium(a, b, r) for a, b in pcs]
        face = fs[0].fuse(*fs[1:]).clean() if len(fs) > 1 else fs[0]
        for f in face.Faces():
            tools.append(cq.Solid.extrudeLinear(f, cq.Vector(0, 2 * r, 0)).translate(cq.Vector(0, y - r, 0)))
    return tools, rest


def _carve(args):
    name, shape_brep, segs, mid_segs, r, tol, fill, rt = args
    import cadquery as cq
    sh = cq.Shape.importBrep(__import__("io").BytesIO(shape_brep))
    bb = sh.BoundingBox()
    lo = np.array([bb.xmin, bb.ymin, bb.zmin]) - 1
    hi = np.array([bb.xmax, bb.ymax, bb.zmax]) + 1
    inside = lambda S: [(p, q) for p, q in S if np.all(np.minimum(p, q) <= hi) and np.all(np.maximum(p, q) >= lo)]
    keep = prune(inside(segs), tol)
    # the strand between two cut angles: add the pieces that stray more than `fill` from what is cut
    # (only where a strand moves fast relative to this body, e.g. the approach to a pulley)
    if keep and mid_segs:
        Pk, Qk = np.array([a for a, _ in keep]), np.array([b for _, b in keep])
        s_ = np.linspace(0, 1, 7)[:, None]
        extra = []
        for p, q in inside(mid_segs):
            X = p + s_ * (q - p)
            if _seg_dist_pts(X, Pk, Qk).min(1).max() > fill:
                extra.append((p, q))
        extra = prune(extra, tol)
    else:
        extra = []
    if name in PINS:                                      # lanes through the notch: one planar cut per lane
        ax = 0.5 * (bb.xmin + bb.xmax)
        pr = 0.5 * (bb.zmax - bb.zmin)
        near = [(p, q) for p, q in keep if float(_seg_dist_pts(np.array([[ax, 0.0]]), np.array([[p[0], p[2]]]),
                                                               np.array([[q[0], q[2]]]))[0, 0]) < pr + r + 1e-3]
        planar, rest = _planar_tools(near, r)
        tools = planar + tube_solids(rest, r)
    else:
        tools = tube_solids(keep, r)
    out, skipped = _main_solid(sh), []
    for k in range(0, len(tools), 40):
        out = _cut_checked(out, tools[k:k + 40], skipped)
    # the in-between pieces: cut only those where the strand itself (+0.03) would still touch the part
    fills, n_fill = [], 0
    for (p, q), thin in zip(extra, (tube_solids([e], rt + 0.03) for e in extra)):
        if any(t.distance(out) < 1e-6 for t in thin):
            fills += tube_solids([(p, q)], r + 0.02)          # not the base tubes' radius: near-coincident faces fail
            n_fill += 1
    for k in range(0, len(fills), 40):
        out = _cut_checked(out, fills[k:k + 40], skipped)
    # a later cut can put material back into an earlier channel: recut the tools whose centre is inside again
    for _ in range(2):
        back = [t for t in tools + fills if any(out.isInside(c, 1e-4) for c in _centres([t]))]
        if not back:
            break
        for k in range(0, len(back), 10):
            out = _cut_checked(out, back[k:k + 10], skipped)
    refilled = sum(out.isInside(c, 1e-4) for c in _centres(tools + fills))
    try:
        cl = _main_solid(out.clean())
        if cl.isValid() and abs(cl.Volume() - out.Volume()) < 1e-3:
            out = cl                                      # clean() can break a valid shape; keep the uncleaned one then
    except Exception:
        pass
    buf = __import__("io").BytesIO()
    out.exportBrep(buf)
    return name, buf.getvalue(), dict(tubes=len(keep), fill_tubes=n_fill, skipped=skipped, centres_inside=int(refilled))


def brep(s):
    import io
    b = io.BytesIO()
    s.exportBrep(b)
    return b.getvalue()


def unbrep(b):
    import io
    return cq.Shape.importBrep(io.BytesIO(b))


def build_parts(c, procs=None):
    G = Geo(c)
    P = G.raw()
    M, D = finger_model(c)
    me = c["finger"]["mech"]
    st = me["channel_step_deg"]
    segs = strand_segments(M, D, sweeps(c, step=st) + [{}], x_min=G.FM.x_wrist - 3)
    mids = strand_segments(M, D, sweeps(c, step=st, offset=st / 2), x_min=G.FM.x_wrist - 3)
    rt = me["strand_r"]
    # prune tolerance: a dropped tube lies within tol of a kept one, so the channel still clears the strand
    jobs = [(n, brep(s), segs[PARTS[n]], [] if n in PINS else mids[PARTS[n]],
             rt + (0.05 if n in PINS else me["channel_clear"]), 0.03 if n in PINS else 0.08, me["channel_fill"], rt)
            for n, s in P.items()]
    ctx = mp.get_context("spawn")
    from concurrent.futures import ProcessPoolExecutor   # a crashed worker raises here instead of hanging a Pool
    with ProcessPoolExecutor(procs or min(len(jobs), max(1, mp.cpu_count() - 2)), mp_context=ctx) as ex:
        res = list(ex.map(_carve, jobs))
    return {n: unbrep(b) for n, b, _ in res}, {n: k for n, _, k in res}


# ---------------------------------------------------------------------- check
_W = {}


def _init_check():
    c = load_config()
    _W["c"] = c
    _W["parts"] = {p.stem: unbrep(p.read_bytes()) for p in OUT.glob("*.brep")}
    _W["M"], _W["D"] = finger_model(c)


def place(s, pos, Rm):
    """s moved by the rigid motion (Rm, pos): built from a quaternion, since OCCT refuses a matrix that is
    orthogonal only to MuJoCo's precision."""
    import mujoco
    from OCP.gp import gp_Quaternion, gp_Trsf, gp_Vec
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rm, float).ravel())
    T = gp_Trsf()
    T.SetRotation(gp_Quaternion(q[1], q[2], q[3], q[0]))
    T.SetTranslationPart(gp_Vec(*map(float, pos)))
    return cq.Shape.cast(BRepBuilderAPI_Transform(s.wrapped, T, True).Shape())


def check_config(q):
    c, parts, M, D = _W["c"], _W["parts"], _W["M"], _W["D"]
    set_q(M, D, q)
    bp = body_poses(M, D)
    placed = {n: place(s, *bp[PARTS[n]]) for n, s in parts.items()}
    bbs = {n: s.BoundingBox() for n, s in placed.items()}

    def near(a, b, m=0.2):
        A, B = bbs[a], bbs[b]
        return not (A.xmax + m < B.xmin or B.xmax + m < A.xmin or A.ymax + m < B.ymin or B.ymax + m < A.ymin
                    or A.zmax + m < B.zmin or B.zmax + m < A.zmin)

    hits = []
    names = sorted(placed)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if PARTS[a] == PARTS[b] or not near(a, b):
                continue
            v = placed[a].intersect(placed[b]).Volume()
            if v > 1e-3:
                hits.append([a, b, round(v, 4)])
    # strands (true radius) against every part
    rt = c["finger"]["mech"]["strand_r"]
    strands, sh = [], []
    for i in range(M.ntendon):
        pts = polyline(M, D, i, step_deg=2.0) * 1e3
        strands.append(pts)
        segs = [(p, r) for p, r in zip(pts[:-1], pts[1:]) if max(p[0], r[0]) > c["sim"]["x_wrist"] * 1e3 - 2.5]
        comp = cq.Compound.makeCompound(tube_solids(segs, rt))
        bb = comp.BoundingBox()
        for n in names:
            B = bbs[n]
            if bb.xmax < B.xmin or B.xmax < bb.xmin or bb.ymax < B.ymin or B.ymax < bb.ymin or bb.zmax < B.zmin or B.zmax < bb.zmin:
                continue
            v = placed[n].intersect(comp).Volume()
            if v > 1e-3:
                sh.append([M.tendon(i).name, n, round(v, 4)])
    # strand to strand
    dmin = 1e9
    pair = None
    S = [s[s[:, 0] > c["sim"]["x_wrist"] * 1e3 + 0.5] for s in strands]
    for i in range(len(S)):
        for k in range(i + 1, len(S)):
            d = seg_dist(S[i], S[k])
            if d < dmin:
                dmin, pair = d, [M.tendon(i).name, M.tendon(k).name]
    return dict(q=q, parts=hits, strands=sh, strand_gap=round(dmin - 2 * rt, 3), pair=pair)


def seg_dist(A, B, n=6):
    """Smallest distance between two polylines (sampled finely)."""
    def sample(P):
        out = [P[0]]
        for p, q in zip(P[:-1], P[1:]):
            L = np.linalg.norm(q - p)
            k = max(1, int(L / 0.1))
            out.extend(p + (q - p) * t for t in np.linspace(0, 1, k + 1)[1:])
        return np.array(out)
    a, b = sample(A), sample(B)
    best = 1e9
    for k in range(0, len(a), 2000):
        d = np.linalg.norm(a[k:k + 2000, None, :] - b[None, :, :], axis=2).min()
        best = min(best, d)
    return float(best)


def run_check(configs, procs=None):
    ctx = mp.get_context("spawn")
    with ctx.Pool(procs or max(1, min(18, mp.cpu_count() - 2)), initializer=_init_check) as pool:
        return pool.map(check_config, configs, chunksize=2)


# ---------------------------------------------------------------------- web
def mesh(w, tol=0.01, ang=0.2):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_web.stl"
    cq.exporters.export(cq.Workplane().add(w), str(tmp), tolerance=tol, angularTolerance=ang)
    raw = tmp.read_bytes()
    tmp.unlink()
    n = int.from_bytes(raw[80:84], "little")
    tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return dict(tri=n, pos=base64.b64encode(tri["v"].astype("<f4").tobytes()).decode())


def b64f(a):
    return base64.b64encode(np.asarray(a, "<f4").tobytes()).decode()


DEMO = [  # (seconds, label, target angles); each step moves linearly from the last
    (1.0, "まっすぐ", {}),
    (2.0, "ABD：左右に振る（-20°）", {"ABD": -20}), (2.5, "ABD：+20°", {"ABD": 20}), (1.5, "ABD：0°", {"ABD": 0}),
    (2.5, "MCP：曲げる（90°）", {"MCP": 90}), (2.0, "MCP：伸ばす", {"MCP": 0}),
    (2.5, "PIP：曲げる（100°）", {"PIP": 100}), (2.0, "PIP：伸ばす", {"PIP": 0}),
    (2.5, "DIP：曲げる（80°）", {"DIP": 80}), (2.0, "DIP：伸ばす", {"DIP": 0}),
    (3.0, "にぎる（全部いちばん曲げる）", {"MCP": 90, "PIP": 100, "DIP": 80}),
    (2.0, "にぎったまま ABD +20°", {"MCP": 90, "PIP": 100, "DIP": 80, "ABD": 20}),
    (2.5, "にぎったまま ABD -20°", {"MCP": 90, "PIP": 100, "DIP": 80, "ABD": -20}),
    (3.0, "まっすぐに戻す", {}),
]


def demo_frames(fps=30):
    out, last = [], {n: 0.0 for n in JOINTS}
    for dur, label, tgt in DEMO:
        goal = {n: float(tgt.get(n, 0.0)) for n in JOINTS}
        k = max(1, int(round(dur * fps)))
        for i in range(k):
            s = (i + 1) / k
            s = 0.5 - 0.5 * math.cos(math.pi * s)
            out.append((label, {n: last[n] + (goal[n] - last[n]) * s for n in JOINTS}))
        last = goal
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="use the parts in cad/out/finger (skip the build)")
    a = ap.parse_args()
    t0 = time.time()
    c = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    if a.reuse:
        W = {p.stem: unbrep(p.read_bytes()) for p in OUT.glob("*.brep")}
        nseg = {}
    else:
        W, nseg = build_parts(c)
        for old in OUT.glob("*.brep"):
            old.unlink()
        for n, s in W.items():
            (OUT / f"{n}.brep").write_bytes(brep(s))
            cq.exporters.export(cq.Workplane().add(s), str(OUT / f"{n}.step"))
            cq.exporters.export(cq.Workplane().add(s), str(OUT / f"{n}.stl"), tolerance=0.01, angularTolerance=0.2)
    info = {n: dict(volume=round(s.Volume(), 1), solids=len(s.Solids())) for n, s in W.items()}
    print(f"built {len(W)} parts {time.time() - t0:.0f} s", {n: (v['solids'], v['volume']) for n, v in info.items()}, flush=True)
    for old in WEB.glob("*.json"):
        old.unlink()
    for n, s in W.items():
        (WEB / f"{n}.json").write_text(json.dumps(mesh(s)))
    # demo animation: body poses and strand polylines from the model
    M, D = finger_model(c)
    fr = demo_frames()
    bodies = ["yoke", "prox", "mid", "dist"]
    pose, strands, counts = [], [], []
    for label, q in fr:
        set_q(M, D, q)
        bp = body_poses(M, D)
        for b in bodies:
            x, Rm = bp[b]
            qu = np.zeros(4)
            import mujoco
            mujoco.mju_mat2Quat(qu, Rm.ravel())
            pose.extend([*x, *qu])
        for i in range(M.ntendon):
            p = polyline(M, D, i, step_deg=3.0) * 1e3
            p = p[1:]                                        # from the wrist eyelet on (the slider is not a real point)
            counts.append(len(p))
            strands.extend(p.ravel())
    tl = [round(c["finger"]["mech"]["strand_r"], 3)]
    check = None
    if not a.no_check:
        st = c["finger"]["mech"]["channel_step_deg"]
        cfgs = sweeps(c, step=st, offset=st / 4) + grid(c, 3)          # between the angles the channels were cut at
        res = run_check(cfgs)
        bad = [r for r in res if r["parts"] or r["strands"]]
        gmin = min(res, key=lambda r: r["strand_gap"])
        check = dict(configs=len(res), with_overlap=len(bad), overlaps=bad[:40], min_strand_gap=gmin["strand_gap"],
                     min_gap_at=gmin["q"], min_gap_pair=gmin["pair"], ok=not bad and gmin["strand_gap"] > 0.05)
        print(f"check: {len(res)} configurations, overlaps in {len(bad)}, smallest gap between strands {gmin['strand_gap']} mm "
              f"({gmin['pair']} at {gmin['q']})  {time.time() - t0:.0f} s")
        for r in bad[:12]:
            print("  ", r)
    # tendon length change per joint (from the model): the coupling and the loop's stretch
    def lens(q):
        set_q(M, D, q)
        return D.ten_length.copy() * 1e3
    L0 = lens({})
    names = [M.tendon(i).name for i in range(M.ntendon)]
    import itertools
    loop = np.zeros(4)
    for q in grid(c, 5):
        d = lens(q) - L0
        loop = np.maximum(loop, np.abs(d[0::2] + d[1::2]))
    per_joint = {}
    for n, (lo, hi) in zip(JOINTS, c["finger"]["range_deg"]):
        for v in (lo, hi):
            if v:
                per_joint[f"{n} {v:g}°"] = dict(zip(names, np.round(lens({n: v}) - L0, 3).tolist()))
    anim = dict(fps=30, n=len(fr), labels=[l for l, _ in fr], q=[[round(q[n], 2) for n in JOINTS] for _, q in fr],
                bodies=bodies, pose=b64f(pose), tendons=names, counts=counts, strands=b64f(strands), strand_r=tl[0],
                parts=[dict(name=n, body=PARTS[n], rgba=[*COLORS[n][0], COLORS[n][1]], note=NOTES.get(n, ""),
                            volume_mm3=info[n]["volume"], solids=info[n]["solids"]) for n in W],
                check=check, lengths=per_joint, loop_max=dict(zip(JOINTS, np.round(loop, 3).tolist())))
    (WEB / "anim.json").write_text(json.dumps(anim, ensure_ascii=False, separators=(",", ":")))
    (RES / "finger_mech.json").write_text(json.dumps(dict(parts=info, channels=nseg, check=check, lengths=per_joint,
                                                          loop_max=anim["loop_max"]), ensure_ascii=False, indent=1))
    print(f"-> {WEB}  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
