"""Design 2 (案2): printable parts of the preselect / commit mechanism and the module (N2 = 1),
their motion, and the check that they neither collide nor float.

    python -m cad.build_v2              # parts + animation + check (every 3rd frame and key frames)
    python -m cad.build_v2 --quick      # every 9th frame

Outputs
    cad/out/v2/*.step, *.stl                 printable parts (gitignored)
    viz/web/v2/*.json, manifest.json, anim.json   for viz/web/v2.html
    results/v2/check.json                    design numbers and the check

Values: config/v2.yaml. Shapes, motion and frames: orf/v2_mech.py. Each mesh is in its own
local frame; a pose (x, y, z, rz) places it (world = translate . rotate_z . local).
Local frames: 'module' parts in the module frame, 'radial' parts (rod, button, lock pin) along
+x with x = distance from the forearm axis, the rest in the world frame.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import multiprocessing as mp
import pathlib
import time

import cadquery as cq
import numpy as np
from shapely.affinity import rotate as srot, translate as stra
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union

from orf import involute
from orf.v2_mech import (DEFORM, V2, Timeline, deflections, instance_list, poses, pulley_spots, ring_leaf_root, rot,
                         strand_z, tendon_anchor, tendon_line, tendon_paths, wire_gaps)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "cad" / "out" / "v2"
WEB = ROOT / "viz" / "web" / "v2"
RES = ROOT / "results" / "v2"


# ---------------------------------------------------------------------- helpers
def poly(pts, z0, z1):
    pts = [tuple(map(float, p)) for p in pts]
    return cq.Workplane("XY").polyline(pts).close().extrude(z1 - z0).translate((0, 0, z0))


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0).translate(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))


def tube(r0, r1, z0, z1):
    w = cq.Workplane("XY").circle(r1)
    if r0 > 0:
        w = w.circle(r0)
    return w.extrude(z1 - z0).translate((0, 0, z0))


def sector(r0, r1, a0, a1, z0, z1, n=48):
    t = np.radians(np.linspace(a0, a1, n))
    pts = np.vstack([np.stack([r1 * np.cos(t), r1 * np.sin(t)], 1), np.stack([r0 * np.cos(t[::-1]), r0 * np.sin(t[::-1])], 1)])
    return poly(pts, z0, z1)


def cyl(x, y, r, z0, z1):
    return cq.Workplane("XY").center(x, y).circle(r).extrude(z1 - z0).translate((0, 0, z0))


def rotz(w, deg):
    return w.rotate((0, 0, 0), (0, 0, 1), deg)


def hexagon(af, z0, z1):
    """A hexagonal prism on the z axis, af across flats (flats normal to x at 0 deg)."""
    return cq.Workplane("XY").polygon(6, af / math.cos(math.pi / 6)).extrude(z1 - z0).translate((0, 0, z0))


def dd_bore(r, flat_r, z0, z1, deg=0.0):
    """A double-D hole (or shaft) on the z axis: a circle of radius r cut by two flats at +-flat_r (normal along x,
    turned by deg)."""
    return rotz(cyl(0, 0, r, z0, z1).intersect(box(-flat_r, flat_r, -r - 1, r + 1, z0 - 1, z1 + 1)), deg)


def shp(g, z0, z1):
    """shapely polygon (or multipolygon) -> extruded solid (holes kept)."""
    geoms = getattr(g, "geoms", [g])
    out = None
    for p in geoms:
        if p.area < 1e-4:
            continue
        w = poly(np.array(p.exterior.coords)[:-1], z0, z1)
        for h in p.interiors:
            w = w.cut(poly(np.array(h.coords)[:-1], z0 - 0.1, z1 + 0.1))
        out = w if out is None else out.union(w)
    return out


def stadium(x0, y0, x1, y1, r, z0, z1, r1=None, end1=True):
    """The hull of two circles (radius r at (x0, y0), r1 at (x1, y1)) with true arcs: two cylinders and the
    quadrilateral between their outer tangents."""
    r1 = r if r1 is None else r1
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    s_ = (r - r1) / L                                                  # outer tangents of two circles
    c_ = math.sqrt(max(1 - s_ * s_, 0.0))
    pts = []
    for q in (1, -1):
        nx, ny = s_ * ux - q * c_ * uy, s_ * uy + q * c_ * ux          # unit normal of the tangent line
        pts.append(((x0 + r * nx, y0 + r * ny), (x1 + r1 * nx, y1 + r1 * ny)))
    quad = poly([pts[0][0], pts[0][1], pts[1][1], pts[1][0]], z0, z1)
    w = quad.union(cyl(x0, y0, r, z0, z1))
    return w.union(cyl(x1, y1, r1, z0, z1)) if end1 else w


def trilobe(r0, e, n=180):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = r0 + e * np.cos(3 * t)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def dogs(n, r0, r1, deg, phase, z0, z1):
    w = None
    for k in range(n):
        a = phase + 360.0 * k / n
        s = sector(r0, r1, a - deg / 2, a + deg / 2, z0, z1, 8)
        w = s if w is None else w.union(s)
    return w


# ---------------------------------------------------------------------- rounded roots (2026-12-16)
# Every root where a pin, post, arm, hook, jaw or plate leaves its part gets a concave fillet (printed parts
# break at sharp inside corners). Only the fits are left sharp: grooves, slots, pockets, holes, dog teeth.
# The fillets are found as the part's sharp concave edges inside a region (part frame) and rounded by OCC;
# what they add is checked against every other part in every frame like the rest.
GEAR_ROOT_R = 0.25          # gear tooth roots (within the root clearance 0.25 m)


def gear_poly(pts, z0, z1, internal=False, r=GEAR_ROOT_R):
    """A gear's outline with the tooth roots rounded (external: closing; internal hole: opening)."""
    g = Polygon(pts).buffer(0)
    g = g.buffer(-r, quad_segs=6).buffer(r, quad_segs=6) if internal else g.buffer(r, quad_segs=6).buffer(-r, quad_segs=6)
    return poly(np.array(g.simplify(0.002).exterior.coords)[:-1], z0, z1)


def concave_edges(shape, ang_min=25.0):
    """Sharp re-entrant edges of a solid: [(edge, midpoint (x, y, z))]."""
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    m = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape.wrapped, TopAbs_EDGE, TopAbs_FACE, m)
    out = []
    for i in range(1, m.Extent() + 1):
        e = cq.Edge(TopoDS.Edge_s(m.FindKey(i)))
        fs = [cq.Face(TopoDS.Face_s(f)) for f in m.FindFromIndex(i)]
        if len(fs) != 2 or e.Length() < 0.03:
            continue
        p, t = e.positionAt(0.5), e.tangentAt(0.5)
        try:
            n1, n2 = fs[0].normalAt(p), fs[1].normalAt(p)
        except Exception:                                              # noqa: BLE001
            continue
        if math.degrees(math.acos(max(-1.0, min(1.0, n1.dot(n2))))) < ang_min:
            continue
        d = t.cross(n1)
        if fs[0].distance(cq.Vertex.makeVertex(*(p + d * 0.02).toTuple())) > fs[0].distance(cq.Vertex.makeVertex(*(p - d * 0.02).toTuple())):
            d = -d
        if n2.dot(d) > 0.05:
            out.append((e, p.toTuple()))
    return out


def section_poly(sh, z, n=0):
    """The solid's cross-section at height z as a shapely (multi)polygon (holes kept)."""
    from shapely.geometry import MultiPolygon
    sl = sh.intersect(cq.Solid.makeBox(400, 400, 0.01, cq.Vector(-200, -200, z - 0.005)))
    polys = []
    for f in sl.Faces():
        if abs(f.normalAt().z) < 0.99 or f.Center().z < z:
            continue
        def ring(wire):
            L = wire.Length()
            m = max(24, int(L / 0.05))
            return [wire.positionAt(t).toTuple()[:2] for t in np.linspace(0, 1, m, endpoint=False)]
        polys.append(Polygon(ring(f.outerWire()), [ring(w) for w in f.innerWires()]).buffer(0))
    return unary_union(polys) if polys else MultiPolygon()


def add_cove(w, z_face, sign, R, region=None, step=0.1):
    """A concave fillet of radius R all round whatever leaves the face at z_face (sign +1: it rises above the
    face, -1: it hangs below), on the face's own material only (the face's cross-section; holes, slots and
    grooves in the face stay as they are). Built from slices `step` thick (finer than a printed layer)."""
    sh = w.val() if hasattr(w, "val") else w
    F = section_poly(sh, z_face + sign * 0.03)                        # what leaves the face
    base = section_poly(sh, z_face - sign * 0.03)                     # the face's material
    if region is not None:
        base = base.intersection(region)
    n = max(4, int(math.ceil(R / step)))
    inner = F.buffer(-0.03, quad_segs=4)                               # overlap into the protrusion: no coincident faces
    sls = []
    for k in range(n):
        s0, s1 = R * k / n, R * (k + 1) / n
        sm = 0.5 * (s0 + s1)
        e = R - math.sqrt(max(R * R - (R - sm) ** 2, 0.0))
        ring_ = F.buffer(e, quad_segs=8).difference(inner).intersection(base.buffer(-0.01))
        ring_ = ring_.simplify(0.005)
        if ring_.is_empty or ring_.area < 1e-4:
            continue
        za, zb = sorted((z_face + sign * (s0 - 0.03), z_face + sign * s1))
        sl = shp(ring_, za, zb)
        if sl is not None:
            sls.append(sl.val())
    if not sls:
        return cq.Workplane("XY").newObject([sh])
    f = sh.fuse(*sls)
    if len(f.Solids()) > len(sh.Solids()):                             # chips of the cove cut off by the region's edge
        f = cq.Compound.makeCompound(sorted(f.Solids(), key=lambda q: -q.Volume())[:len(sh.Solids())]) if len(sh.Solids()) > 1 else max(f.Solids(), key=lambda q: q.Volume())
    return cq.Workplane("XY").newObject([f])


def round_roots(w, rules, log=None):
    """rules: [(name, test(x, y, z) -> bool, R, clip solid or None)]. Each rule's edges are filleted together;
    if OCC refuses, each edge alone, then smaller radii."""
    sh = w.val() if hasattr(w, "val") else w
    for name, test, R, clip in rules:
        if isinstance(test, tuple) and test[0] == "cove":                 # ("cove", z_face, sign, region)
            _k, zf, sg, region = test
            v0 = sh.Volume()
            sh = add_cove(sh, zf, sg, R, region).val()
            if log is not None:
                log.append((name, "cove", round(sh.Volume() - v0, 3)))
            continue
        edges = [e for e, p in concave_edges(sh) if test(*p)]
        if not edges:
            if log is not None:
                log.append((name, 0, None))
            continue
        done = None
        for r in (R, 0.7 * R, 0.5 * R):
            try:
                f = sh.fillet(r, edges)
                if f.isValid():
                    done = (f, r)
                    break
            except Exception:                                          # noqa: BLE001
                pass
        if done is None:                                               # one edge at a time
            n_ok, f = 0, sh
            for e in edges:
                for r in (R, 0.7 * R, 0.5 * R, 0.3 * R):
                    try:
                        g = f.fillet(r, [x for x in f.Edges() if x.isSame(e)] or [e])
                        if g.isValid():
                            f, n_ok = g, n_ok + 1
                            break
                    except Exception:                                  # noqa: BLE001
                        pass
            done = (f, f"{n_ok}/{len(edges)} edges")
        sh = done[0]
        if clip is not None:
            sh = sh.intersect(clip.val() if hasattr(clip, "val") else clip)
        if log is not None:
            log.append((name, len(edges), done[1]))
    return cq.Workplane("XY").newObject([sh])


def _near(c, d):
    return lambda x, y, z: (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2 < d * d


def _ang_near(x, y, angs, tol):
    a = math.degrees(math.atan2(y, x))
    return any(abs((a - b + 180) % 360 - 180) < tol for b in angs)


def _ring_cove_region(V):
    """Where the ring's tooth walls may get their root fillet under the ring: not next to the plate's hooks
    (their lips reach in under the ring's rim, 1° from the walls' -12° side)."""
    hk = V.cm["hooks"]
    reg = Point(0, 0).buffer(30, 256)
    for m in V.angs:
        h = m + hk["deg_from_module"]
        t = np.radians(np.linspace(h - 8, h + 8 + hk["wider_deg"], 24))
        reg = reg.difference(Polygon(np.vstack([np.stack([30 * np.cos(t), 30 * np.sin(t)], 1),
                                                np.stack([13.9 * np.cos(t[::-1]), 13.9 * np.sin(t[::-1])], 1)])))
    return reg


def _plate_cove_region(P):
    """The plate's top face around the leaf clamp, less the return leaf's footprint (it leaves the clamp
    0.15 above the face) and 0.3 around it."""
    x, y, z, a = ring_leaf_root(P.V)
    lf = P.ring_leaf().val().moved(cq.Location(cq.Vector(x, y, z), cq.Vector(0, 0, 1), a))
    b = lf.BoundingBox()
    foot = section_poly(lf, (b.zmin + b.zmax) / 2)
    return Point(0, 0).buffer(40, 256).difference(foot.buffer(0.3))


def _hook_cove_region(P):
    """The plate's underside round the hooks: inside the mid tube's shelves (r 18.1), 0.2 clear of the cases."""
    V, hk = P.V, P.V.cm["hooks"]
    out = []
    for m in V.angs:
        h = m + hk["deg_from_module"]
        t = np.radians(np.linspace(h - 12, h + hk["body_deg"] + 8, 32))
        out.append(Polygon(np.vstack([np.stack([17.8 * np.cos(t), 17.8 * np.sin(t)], 1), np.stack([12.9 * np.cos(t[::-1]), 12.9 * np.sin(t[::-1])], 1)])))
        a = math.radians(m)
        out[-1] = out[-1].difference(Point(V.Rm * math.cos(a), V.Rm * math.sin(a)).buffer(P.mo["case"]["r"][1] + 0.2, 128))
    return unary_union(out)


def round_rules(P, name):
    """The fillets of each printed part (part frame)."""
    V, c = P.V, P.c
    R_ = lambda x, y: math.hypot(x, y)
    if name == "ring":
        rg, pn = V.cm["ring"], V.cm["return_leaf"]["pin"]
        a = math.radians(pn["deg"])
        px, py, z1 = pn["r"] * math.cos(a), pn["r"] * math.sin(a), rg["z"][1]
        # the cove first: the pin fillet done first leaves the fused cove an invalid solid
        return [("歯の壁とリングの根元 R0.8", ("cove", rg["z"][0], -1, _ring_cove_region(V)), 0.8, None),
                ("リングのピンの根元 R1.2", lambda x, y, z: abs(z - z1) < 0.1 and math.hypot(x - px, y - py) < pn["d"] / 2 + 0.2, 1.2,
                 tube(rg["r"][0], 40, -20, 40))]
    if name == "plate":
        p, hk = c["plate"], V.cm["hooks"]
        z0, z1 = p["z"]
        x, y, _z, a = ring_leaf_root(V)
        hooks = [m + hk["deg_from_module"] for m in V.angs]
        # the arms' roots (and the pads', the outer ring's): rounded R1.5 in the outline itself (plate())
        near_hk = lambda X, Y: 14.5 < R_(X, Y) < hk["r"][1] + 0.3 and _ang_near(X, Y, hooks, 20)
        return [("つめの根元 R0.8", ("cove", z0, -1, _hook_cove_region(P)), 0.8, None),
                ("つめの受け R0.6", lambda X, Y, Z: near_hk(X, Y) and abs(Z - hk["lip_z"][1]) < 0.1, 0.6, None),
                ("リングの軸の根元 R0.4", lambda X, Y, Z: abs(R_(X, Y) - p["spigot"]["r"][1]) < 0.1 and abs(Z - z0) < 0.1, 0.4, None),
                ("板ばねの押さえの根元 R0.8（板ばねの下は除く）", ("cove", z1, 1, _plate_cove_region(P)), 0.8, None)]
    if name == "fork":
        pd = P.mo["fork_pad"]
        return [("レールと台の根元 R1.0", ("cove", pd["z"][0], -1, None), 1.0, None),
                ("柱の根元 R0.8", lambda x, y, z: abs(z - pd["z"][1]) < 0.1, 0.8, None),
                ("シフタの窓の角 R0.25", lambda x, y, z: z < 0 and 7.1 < R_(x, y) < 9.0, 0.25, None)]
    if name == "lock_pin":
        lp = c["lock_pin"]
        xb = lp["tip_locked"] - lp["blade"]["length"]
        return [("先の板の根元 R0.5", lambda x, y, z: abs(x - xb) < 0.1, 0.5, None)]
    if name == "case":
        cd = P.mo["case_disc"]
        ea = c["housing"]["case_ear"]
        return [
                ("耳の根元 R1.0（下の面は隔壁の台に乗るので除く）", lambda x, y, z: abs(R_(x, y) - P.mo["case"]["r"][1]) < 0.15 and abs(y) > 4.0 and x < 0
                 and ea["z"][0] + 0.1 < z < ea["z"][1] + 0.1, ea["root_R"], None),
                ("ロックピンの案内の根元 R0.6", lambda x, y, z: x < -9.9 and 3.0 < abs(y) < 3.6 and 5.5 < z < 8.5, 0.6, None),
                ("ボタンの窓の角 R0.8", lambda x, y, z: -9.7 < x < -9.3 and 2.6 < abs(y) < 3.0 and 1.9 < abs(z) < 2.3, 0.8, None)]
    if name == "input":
        f, idc = c["gears"]["small_face"], P.mo["input_disc"]
        return [("軸の根元（歯車の上）R0.8", lambda x, y, z: abs(R_(x, y) - idc["shaft_r"]) < 0.1 and abs(z - f[1]) < 0.1, 0.8, None),
                ("軸の根元（爪の円板の下）R0.8", lambda x, y, z: abs(R_(x, y) - idc["shaft_r"]) < 0.1 and abs(z - idc["z"][0]) < 0.1, 0.8, None)]
    if name == "output":
        return [("軸の段 R0.3（上の段だけ：下の段 z -14.7 は入力歯車の穴の中）", lambda x, y, z: abs(R_(x, y) - P.mo["shaft"]["top_journal_r"]) < 0.1 and abs(z - 29.5) < 0.1, 0.3, None),
                ("ドラムの下の根元 R1.0", lambda x, y, z: abs(R_(x, y) - P.mo["shaft"]["r"]) < 0.1 and abs(z - P.mo["drum"]["z"][0]) < 0.1, 1.0, None)]
    if name == "shifter":
        return [("軸の根元 R0.5", lambda x, y, z: True, 0.5, None)]
    if name == "slider":
        # the pin's root is flush with the button's cam face (gap 0): left sharp
        return [("あごの根元 R0.5", lambda x, y, z: z > 19.0, 0.5, None)]
    if name == "button":
        return [("耳の根元 R0.8", lambda x, y, z: 17.0 < x < 20.0 and abs(y - 2.56) < 0.4, 0.8, None)]
    if name == "cup":
        ge = c["writer_drive"]["geneva"]
        cp = c["writer"]["cup"]
        return [("筒と十字車（外）R1.5", lambda x, y, z: abs(z - ge["z"][1]) < 0.1 and abs(R_(x, y) - cp["r"][1]) < 0.1, 1.5, None),
                ("筒と十字車（内）R1.0", lambda x, y, z: abs(z - ge["z"][1]) < 0.1 and abs(R_(x, y) - cp["r"][0]) < 0.1, 1.0, None)]
    if name == "rod":
        return [("立ち上がりの根元 R0.4", lambda x, y, z: abs(x - 6.6) < 0.1, 0.4, None),
                ("舌の根元 R0.4", lambda x, y, z: 1.3 < abs(y) < 1.8 and 3.5 < z < 3.9, 0.4, None)]
    if name == "g1":
        g = c["writer_drive"]["g1"]
        return [("ハブの根元 R0.8", lambda x, y, z: abs(R_(x, y) - g["hub"]["r"]) < 0.1 and min(abs(z - g["face"][0]), abs(z - g["face"][1])) < 0.1, 0.8, None)]
    if name == "g2":
        za = c["writer_drive"]["g2"]["arm"]["z"][1]
        return [("ピン・三日月の根元 R0.25（十字車の下 0.3 に収める）", ("cove", za, 1, None), 0.25, None)]
    if name == "lay_collar":
        c_ = c["collars"]["lay"]
        zt = c_["z"][0] + c_["flange"]["t"]
        return [("つばの根元 R1.0", lambda x, y, z: abs(R_(x, y) - c_["r"][1]) < 0.1 and abs(z - zt) < 0.1, 1.0, None)]
    if name == "transfer_center":
        hb = c["power"]["transfer"]["hub"]
        zt = c["power"]["transfer"]["z"][1]
        return [("ハブの根元 R0.8", lambda x, y, z: abs(R_(x, y) - hb["r"]) < 0.1 and abs(z - zt) < 0.1, 0.8, None)]
    if name.startswith("housing_"):
        hs = c["housing"]
        sg = hs["segments"][name.split("_", 1)[1]]
        angs = [d for e in ("top", "bottom") if e in sg for d in sg[e]["deg"]]
        R0 = hs["r"][0]
        return [("台の根元（筒の壁）R1.0", lambda x, y, z: abs(R_(x, y) - R0) < 0.04 and _ang_near(x, y, angs, 14), hs["boss"]["root_R"], None)]
    if name == "writer_plate":
        gx, gy = V.g2_xy
        zt = c["writer_drive"]["plate"]["z"][1]
        return [("柱の根元 R1.0", lambda x, y, z: abs(z - zt) < 0.1 and math.hypot(x - gx, y - gy) < c["writer_drive"]["tower"]["r"] + 0.1, 1.0, None)]
    return []


# ---------------------------------------------------------------------- parts
class Parts:
    def __init__(self, V: V2):
        self.V, self.c = V, V.c
        self.mo = V.mo
        self.round_log = {}

    def get(self, name):
        """The part as printed: with its roots rounded (round_rules)."""
        w = getattr(self, name)()
        rules = round_rules(self, name)
        if not rules:
            return w
        log = []
        w = round_roots(w, rules, log)
        self.round_log[name] = log
        return w

    # ---- face 2: writer
    def cam(self):
        c = self.c["writer"]["cam"]
        return poly(self.V.cam_xy[::4], *c["z"]).cut(cyl(0, 0, c["bore"], c["z"][0] - 0.1, c["z"][1] + 0.1))

    def cup(self):
        """The turret's cup: the rod's slot (down past the fork's lower jaw) and, on the far side, the tab the
        return spring hooks onto (over the cam, under the lock pins), on a wall that stands on the rim's whole width."""
        V, c, rod = self.V, self.c["writer"]["cup"], self.V.rod
        cam, fk, rs = self.c["writer"]["cam"], rod["fork"], V.rs
        co = c["collar"]                                               # a collar round the slot's root, 45 degrees below
        rc, (zc0, zc1) = co["r"], co["z"]
        rl, zl = co["r_low"], co["tie"][1]                             # wider under the rod and the buttons
        w = tube(*c["r"], *c["z"]).union(cq.Workplane("XZ").polyline([(c["r"][0], zc0 - 1), (c["r"][1], zc0 - rl + c["r"][1]), (rl, zc0), (rl, zl), (rc, zl), (rc, zc1), (c["r"][0], zc1)])
                                          .close().revolve(360, (0, 0, 0), (0, 1, 0)))
        h, Rs = rod["width"] / 2 + c["rod_clear"], c["slot_R"]
        z_slot = cam["z"][0] - fk["gap"] - fk["t"] - 0.1 - c["slot_drop"]
        # the fork's jaw needs the deep slot only to r tie[0]; outside it the collar closes the ring under the rod
        rt_, zt_ = co["tie"]
        sl = box(c["r"][0] - 0.5, rt_, -h, h, z_slot, c["z"][1] + 0.1).edges("|X and <Z").fillet(Rs)
        sl = sl.union(box(rt_ - 0.5, rl + 0.5, -h, h, zt_, c["z"][1] + 0.1).edges("|X and <Z").fillet(co["tie_R"]))
        w = w.cut(sl)
        cp, zc = rs["cup_post"], c["z"][1]
        g = V.rs_geom()
        z0, z1 = fk["tab_z"]
        r_hole_out = -g["hole_post"] + rs["hole_d"] / 2
        ri, ro = c["r"]
        zu, zv, rt = cam["z"][1] + cp["cam_gap"], cp["z_v"], cp["r_out"]
        # section (r, z): the wall stands on the rim's whole width, leans in at 45 degrees (the ring's cone passes outside it),
        # and carries the tab over the cam; inside corners rounded root_R, outside ones R0.4
        # the underside: a 45-degree rib along the wall, then flat from wall to wall (a bridge, no cantilever; the hook fits under it)
        prof = Polygon([(0.5, z0), (r_hole_out + 0.2, z0), (r_hole_out + 0.2 + z0 - zu, zu), (ri, zu), (ri, zc - 3), (ro, zc - 3), (ro, zv),
                        (rt, zv + ro - rt), (rt, z1), (0.5, z1)])
        prof = prof.buffer(cp["root_R"], quad_segs=8).buffer(-cp["root_R"] - 0.4, quad_segs=8).buffer(0.4, quad_segs=8).simplify(0.005)
        post = cq.Workplane("XZ").polyline([tuple(q) for q in np.array(prof.exterior.coords)[:-1]]).close().revolve(360, (0, 0, 0), (0, 1, 0))
        # plan: everything outside the chord x = -r_e, between the wall's radial ends
        t = np.radians(np.linspace(180 - cp["half_deg"], 180 + cp["half_deg"], 32))
        ends = [(ri * math.cos(a), ri * math.sin(a)) for a in (t[-1], t[0])]
        y_ch = 5.5                                                      # the lip's edge, then slanting to the wall's ends (no sharp corner there)
        plan = Polygon([*[(1.3 * ro * math.cos(a), 1.3 * ro * math.sin(a)) for a in t], ends[0], (0.82 * ends[0][0], 0.82 * ends[0][1]), (-cp["r_e"], -y_ch), (-cp["r_e"], y_ch), (0.82 * ends[1][0], 0.82 * ends[1][1]), ends[1]]).buffer(0)
        post = post.intersect(shp(plan, zc - 2, z1 + 1))
        post = post.cut(cyl(g["hole_post"], 0, rs["hole_d"] / 2, z0 - 0.2, z1 + 0.2))
        # the wall's ends on the rim, rounded R end_R: slices 0.1 thick (finer than a printed layer), inside the wall's own outline
        Re, n = cp["end_R"], max(4, int(round(cp["end_R"] / 0.1)))
        for k in range(n):
            s0, s1 = Re * k / n, Re * (k + 1) / n
            e = math.degrees((Re - math.sqrt(Re * Re - (Re - 0.5 * (s0 + s1)) ** 2)) / (0.5 * (ri + ro)))
            r1 = min(ro, ro + zv - (zc + s1))
            for a0, a1 in ((180 - cp["half_deg"] - e, 180 - cp["half_deg"] + 2), (180 + cp["half_deg"] - 2, 180 + cp["half_deg"] + e)):
                post = post.union(sector(ri, r1, a0, a1, zc + s0 - 0.02, zc + s1, 8))
        w = w.union(rotz(post, cp["deg"] - 180.0))
        ge = self.c["writer_drive"]["geneva"]                          # the tube goes down to the Geneva star: one part (the turret)
        w = w.union(tube(*c["r"], ge["z"][1] - 0.01, c["z"][0] + 0.01))
        return w.union(shp(self.star2d().simplify(0.002), *ge["z"]))   # arcs of 1024 facets made this union take minutes

    # ---- face 1: the writer's drive (motor -> coupling -> shaft -> G1 / G2 -> Geneva)
    def star2d(self):
        """Geneva star (8 slots) in the turret's frame: concave arcs at 0, 45, ... deg (one faces the driver at 45 deg
        when the turret is at a module or a station), slots between them."""
        g, ge = self.V.gen, self.c["writer_drive"]["geneva"]
        S = Point(0, 0).buffer(g.b, 256)
        for k in range(g.n):
            s_ = math.pi / g.n + 2 * math.pi * k / g.n
            sl = sbox(g.slot_inner, -g.w_slot / 2, g.b + 2, g.w_slot / 2).union(Point(g.slot_inner, 0).buffer(g.w_slot / 2, 64))
            S = S.difference(srot(sl, s_, origin=(0, 0), use_radians=True))
            c_ = 2 * math.pi * k / g.n
            S = S.difference(Point(g.C * math.cos(c_), g.C * math.sin(c_)).buffer(g.R_concave, 256))
        S = S.difference(Point(0, 0).buffer(ge["bore"], 64))
        return S.buffer(-0.76, quad_segs=8).buffer(0.76, quad_segs=8)                # the horns' tips: nothing under 1.5 mm

    def lock2d(self):
        """The driver's lock crescent in the driver's frame with the pin along +x: the lock disc minus everything
        the star sweeps while it turns (plus the clearance); rounded so that nothing is under 1.5 mm."""
        g, ge = self.V.gen, self.c["writer_drive"]["geneva"]
        S0 = self.star2d()
        cut = []
        for t in np.linspace(-g.half_window - 0.02, g.half_window + 0.02, 241):
            psi = float(g.star_angle(t))
            Sg = srot(S0, psi, origin=(0, 0), use_radians=True)                  # Geneva frame: star at the origin, driver at (C, 0)
            Sd = srot(stra(Sg, -g.C, 0), -(math.pi - t), origin=(0, 0), use_radians=True)   # driver frame: the pin along +x
            cut.append(Sd)
        cut = unary_union(cut).buffer(ge["lock_clear"], quad_segs=8)
        L = Point(0, 0).buffer(ge["r_lock"], 256).difference(cut)
        L = L.buffer(-0.75, quad_segs=8).buffer(0.75, quad_segs=8)
        if hasattr(L, "geoms"):
            L = max(L.geoms, key=lambda q: q.area)
        return L

    def writer_plate(self):
        """The writer motor's bulkhead (to the outer tube): the motor hangs under it on two M1.6 screws (heads in
        counterbores), the layshaft runs in it, and a post carries G2's steel pin."""
        V, wd, pw = self.V, self.c["writer_drive"], self.c["power"]
        p = wd["plate"]
        z0, z1 = p["z"]
        w = tube(p["shaft_hole_r"], p["r"], z0, z1)
        sx = pw["writer_motor"]["screws_x"]
        for x in (sx, -sx):
            w = w.cut(cyl(x, 0, p["screw_hole_r"], z0 - 0.1, z1 + 0.1)).cut(cyl(x, 0, p["cbore"]["r"], z1 - p["cbore"]["depth"], z1 + 0.1))
        ls = pw["layshaft"]
        pa = math.radians(V.pin_ang)
        w = w.cut(cyl(V.Rm * math.cos(pa), V.Rm * math.sin(pa), ls["d"] / 2 + p["lay_clear"], z0 - 0.1, z1 + 0.1))
        gx, gy = V.g2_xy
        w = w.union(cyl(gx, gy, wd["tower"]["r"], z1 - 0.01, wd["tower"]["z_top"]))
        pn = wd["pin"]
        w = w.cut(self._d_shape(pn["d"] / 2 + pn["clear"], pn["d"] / 2 - pn["flat"] + pn["clear"], pn["z"][0], wd["tower"]["z_top"] + 0.1))
        hs = self.c["housing"]
        w = w.union(tube(p["r"] - 0.01, self._rb(), z0, z1))                 # out to the tubes' rebate: clamped and centred between the tubes
        for d in hs["segments"]["writer"]["top"]["deg"]:
            w = w.cut(self._bolt_hole(d, z0 - 1, z1 + 1))
        return w

    def _d_shape(self, r, u_flat, z0, z1):
        """G2's pin (or its hole): a circle of radius r at G2's axis, cut flat at u_flat (the flat faces away from
        the forearm axis)."""
        gx, gy = self.V.g2_xy
        a = math.degrees(math.atan2(gy, gx))
        flat = rotz(box(u_flat, 10, -10, 10, z0 - 1, z1 + 1), a).translate((gx, gy, 0))
        return cyl(gx, gy, r, z0, z1).cut(flat)

    # ---- housing: the outer tube in three pieces, the bulkheads clamped between them, M2 screws and nuts
    def _rb(self):
        """Outer radius of a bulkhead: it fits inside the tubes' rebate (the rim r >= rebate.r) with a clearance."""
        rb = self.c["housing"]["rebate"]
        return rb["r"] - rb["clear"]

    def _bolt_hole(self, deg, z0, z1, r=None):
        hs = self.c["housing"]
        a = math.radians(deg)
        rb = hs["boss"]["r_bolt"] if r is None else r
        return cyl(rb * math.cos(a), rb * math.sin(a), hs["bolt"]["hole"] / 2, z0, z1)

    def _boss(self, deg, z_face, sgn, nut):
        """A boss inside the tube at its end z_face (sgn -1: the boss hangs below a top end, +1: it stands on a
        bottom end), with the M2 hole and, if nut, the slot a nut slides into from the inside. Its far side runs
        into the wall at 45 degrees (printed without support)."""
        hs = self.c["housing"]
        b, bt = hs["boss"], hs["bolt"]
        h = b["h_nut"] if nut else b["h_head"]
        r_in, hw, R0 = b["r_in"], b["half_w"], hs["r"][0]
        z_far = z_face + sgn * h
        blk = box(r_in, R0 + 0.5, -hw, hw, *sorted((z_face, z_far)))
        dz = R0 - r_in
        prof = [(r_in, z_far), (R0 + 0.5, z_far), (R0 + 0.5, z_far + sgn * (dz + 0.5))]
        wedge = cq.Workplane("XZ").polyline(prof).close().extrude(hw, both=True)
        w = blk.union(wedge)
        w = w.cut(cyl(b["r_bolt"], 0, bt["hole"] / 2, z_face - 30, z_face + 30))
        if nut:
            zs = z_face + sgn * b["wall"]
            zs1 = zs + sgn * (bt["nut_h"] + b["slot_clear"])
            ac = bt["nut_af"] / math.sqrt(3)                                 # half the width across corners
            w = w.cut(box(r_in - 1, b["r_bolt"] + ac + b["slot_clear"] / 2, -(bt["nut_af"] + b["slot_clear"]) / 2,
                          (bt["nut_af"] + b["slot_clear"]) / 2, *sorted((zs, zs1))))
        return rotz(w, deg)

    def _shelf(self, deg, z_face):
        """The mid tube's top boss as a long shelf under the face-2 bulkhead's arm: the bulkhead's screw (r_bolt)
        and the two neighbouring case ears' screws, each nut in a slot from the shelf's side."""
        hs = self.c["housing"]
        b, bt, sh = hs["boss"], hs["bolt"], hs["shelf"]
        R0, hw, r_in = hs["r"][0], sh["half_w"], sh["r_in"]
        z_far = z_face - sh["h"]
        w = box(r_in, R0 + 0.5, -hw, hw, z_far, z_face)
        dz = R0 + 0.5 - r_in
        prof = [(r_in, z_far), (R0 + 0.5, z_far), (R0 + 0.5, z_far - dz)]
        w = w.union(cq.Workplane("XZ").polyline(prof).close().extrude(hw, both=True))
        zs0, zs1 = z_face - b["wall"] - bt["nut_h"] - b["slot_clear"], z_face - b["wall"]
        sw = (bt["nut_af"] + b["slot_clear"]) / 2
        ac = bt["nut_af"] / math.sqrt(3) + b["slot_clear"] / 2
        sl = hs["slot"] / 2                                              # slots along the shelf's width (round the forearm axis)
        for x, y, sgn in self._shelf_bolts():
            w = w.cut(stadium(x, y - sl, x, y + sl, bt["hole"] / 2, z_face - 40, z_face + 1))
            ya, yb = sorted((y - sgn * (ac + sl), sgn * (hw + 1)))
            w = w.cut(box(x - sw, x + sw, ya, yb, zs0, zs1))
        return rotz(w, deg)

    def _shelf_bolts(self):
        """(x, y, side) in the shelf's frame (x along its angle): the bulkhead's screw, then the two ear screws.
        side: the way its nut slot opens."""
        V, hs = self.V, self.c["housing"]
        a0 = math.radians(V.angs[0] - V.st_angs[0])                      # module 0 seen from the shelf at st_angs[0]
        out = [(hs["boss"]["r_bolt"], 0.0, 1)]
        for j in (0, 1):
            for (X, Y) in self._ear_points(j):
                t = -math.radians(V.st_angs[0])
                x, y = X * math.cos(t) - Y * math.sin(t), X * math.sin(t) + Y * math.cos(t)
                if abs(y) < hs["shelf"]["half_w"] and x > hs["shelf"]["r_in"]:
                    out.append((x, y, 1 if y > 0 else -1))
        return out

    def _housing(self, key):
        hs = self.c["housing"]
        sg = hs["segments"][key]
        z0, z1 = sg["z"]
        w = tube(hs["r"][0], hs["r"][1], z0, z1)
        for end, zf, sgn in (("top", z1, -1), ("bottom", z0, 1)):
            if end in sg:
                for d in sg[end]["deg"]:
                    w = w.union(self._shelf(d, zf) if sg[end].get("shelf") else self._boss(d, zf, sgn, sg[end]["nut"]))
        w = w.intersect(tube(0, hs["r"][1], z0, z1))
        for end, zf in (("top", z1), ("bottom", z0)):                   # the bolt holes go right through the boss and its slope
            if end in sg and not sg[end].get("shelf"):
                for d in sg[end]["deg"]:
                    w = w.cut(self._bolt_hole(d, zf - 16, zf + 16))
        cp, b = hs["bolt_cap"], hs["boss"]                              # head side: the cap screw's head and the hex key from below
        for end, zf, sgn in (("top", z1, -1), ("bottom", z0, 1)):
            if end in sg and not sg[end].get("shelf") and not sg[end]["nut"]:
                for d in sg[end]["deg"]:
                    zh = zf + sgn * b["h_head"]
                    w = w.cut(rotz(cyl(b["r_bolt"], 0, cp["head_d"] / 2 + cp["bore_clear"], *sorted((zh, zh + sgn * 16))), d))
        rb = hs["rebate"]                                               # the rebate: the outer rim runs on past the end, round the bulkhead
        up, dn = rb[key]
        if up > 0:
            w = w.union(tube(rb["r"], hs["r"][1], z1 - 0.01, z1 + up))
        if dn > 0:
            w = w.union(tube(rb["r"], hs["r"][1], z0 - dn, z0 + 0.01))
        return w

    def housing_mid(self):
        """Outer tube between the face-2 bulkhead (top) and the writer motor's bulkhead (bottom); inside, the ledge
        the ring gear rests on."""
        hs = self.c["housing"]
        w = self._housing("mid")
        lg = hs["ledge"]
        R0 = hs["r"][0]
        za, zb = lg["z"]
        prof = [(lg["r"], zb), (R0 + 0.5, zb), (R0 + 0.5, za - (R0 + 0.5 - lg["r"])), (lg["r"], za)]
        ring = cq.Workplane("XZ").polyline(prof).close().revolve(360, (0, 0, 0), (0, 1, 0))
        w = w.union(ring)
        V, ge = self.V, self.c["writer_drive"]["geneva"]                 # G2's driving pin sweeps r 24 + 9.2 + 1.5: a relief in the ledge
        gx, gy = V.g2_xy
        return w.cut(cyl(gx, gy, V.gen.a + ge["pin_d"] / 2 + 0.4, ge["z"][0] - 2, zb + 0.1))

    def housing_writer(self):
        return self._housing("writer")

    def housing_motor(self):
        return self._housing("motor")

    def gear_plate(self):
        """The gearhead's bulkhead: its output face hangs under it on four M3 screws (heads in counterbores), the
        layshaft's lower end sits in a blind hole, and it is clamped between the writer and motor tubes."""
        hs, V = self.c["housing"], self.V
        gp, gh = hs["gear_plate"], self.c["power"]["gearhead"]
        z0, z1 = gp["z"]
        w = tube(gp["shaft_hole_r"], self._rb(), z0, z1)
        pl = gh["pilot"]                                                 # the gearhead's pilot centres it (the screw holes don't)
        w = w.cut(cyl(0, 0, pl["d"] / 2 + gp["pilot_clear"], z0 - 0.1, z0 + pl["h"] + 0.05))
        sc = gp["screw"]
        for k in range(gh["screws"]["n"]):
            a = math.radians(gh["screws"]["deg0"] + 360.0 * k / gh["screws"]["n"])
            x, y = gh["screws"]["pcd"] / 2 * math.cos(a), gh["screws"]["pcd"] / 2 * math.sin(a)
            w = w.cut(cyl(x, y, sc["hole_r"], z0 - 0.1, z1 + 0.1)).cut(cyl(x, y, sc["cbore_r"], z1 - sc["cbore_depth"], z1 + 0.1))
        ls = self.c["power"]["layshaft"]
        pa = math.radians(V.pin_ang)
        w = w.cut(cyl(V.Rm * math.cos(pa), V.Rm * math.sin(pa), ls["hub"]["r"] + ls["hub"]["clear"], z0 + gp["lay_floor"], z1 + 0.1))   # the layshaft gear's hub turns in it
        for d in hs["segments"]["writer"]["bottom"]["deg"]:
            w = w.cut(self._bolt_hole(d, z0 - 1, z1 + 1))
        return w

    def _m2(self, L, up=False, low=False):
        """M2 pan-head screw (low: a very low head). Down: the head's underside at z = 0, the shank below. Up: the
        head below z = 0."""
        bt = self.c["housing"]["bolt"]
        hdd = self.c["housing"]["bolt_low"] if low else bt
        hd = tube(0, hdd["head_d"] / 2, 0, hdd["head_h"]).faces(">Z").edges().fillet(0.3 if low else 0.5)
        hd = hd.cut(box(-0.25, 0.25, -2, 2, hdd["head_h"] - (0.35 if low else 0.5), hdd["head_h"] + 0.1))
        w = hd.union(tube(0, bt["d"] / 2 - 0.05, -L, 0.01))
        return w.rotate((0, 0, 0), (1, 0, 0), 180) if up else w

    def bolt_m2x6(self):
        return self._m2(6.0)

    def bolt_m2x25(self):
        return self._m2(25.0, low=True)

    def bolt_m2x12(self):
        """M2 x 12 hex socket cap screw, head down (its top at z = 0)."""
        bt, cp = self.c["housing"]["bolt"], self.c["housing"]["bolt_cap"]
        hd = tube(0, cp["head_d"] / 2, 0, cp["head_h"]).faces(">Z").edges().fillet(0.2)
        hx = cq.Workplane("XY").polygon(6, cp["key_af"] / math.cos(math.pi / 6)).extrude(1.2).translate((0, 0, cp["head_h"] - 1.2))
        w = hd.cut(hx).union(tube(0, bt["d"] / 2 - 0.05, -12.0, 0.01))
        return w.rotate((0, 0, 0), (1, 0, 0), 180)

    def nut_m2(self):
        bt = self.c["housing"]["bolt"]
        return (cq.Workplane("XY").polygon(6, 2 * bt["nut_af"] / math.sqrt(3)).extrude(bt["nut_h"])
                .cut(tube(0, bt["d"] / 2, -1, 3)).edges("not |Z").chamfer(0.15))

    def screw_m3(self):
        sc = self.c["housing"]["gear_plate"]["screw"]
        w = tube(0, sc["head_r"], 0, sc["head_h"]).faces(">Z").edges().chamfer(0.3)
        w = w.cut(cq.Workplane("XY").polygon(6, 1.5 / math.cos(math.pi / 6)).extrude(1.5).translate((0, 0, sc["head_h"] - 1.2)))
        return w.union(tube(0, sc["d"] / 2 - 0.05, -sc["L"], 0.01))

    def screw(self):
        sc, p = self.c["writer_drive"]["screw"], self.c["writer_drive"]["plate"]
        zh = p["z"][1] - p["cbore"]["depth"]                          # the head sits on the counterbore's floor
        w = tube(0, sc["head_d"] / 2, zh, zh + sc["head_h"]).faces(">Z").edges().fillet(0.3)
        w = w.cut(box(-0.2, 0.2, -sc["head_d"], sc["head_d"], zh + sc["head_h"] - 0.4, zh + sc["head_h"] + 0.1))
        return w.union(tube(0, sc["d"] / 2 - 0.05, zh - sc["L"], zh + 0.01))

    def coupling(self):
        cp, wm = self.c["writer_drive"]["coupling"], self.c["power"]["writer_motor"]
        z0, z1 = cp["z0"], cp["z0"] + cp["L"]
        w = tube(wm["shaft"]["d"] / 2 + cp["bore_clear"], cp["d"] / 2, z0, z1).faces(">Z or <Z").edges().chamfer(0.3)
        for zc in (z0 + cp["L"] * 0.25, z0 + cp["L"] * 0.75):         # the set screws (M2)
            w = w.cut(cq.Workplane("YZ").center(0, zc).circle(cp["set_d"] / 2).extrude(cp["d"]))
        return w

    def writer_shaft(self):
        s = self.c["writer_drive"]["shaft"]
        return tube(0, s["d"] / 2, *s["z"]).faces(">Z or <Z").chamfer(0.2)

    def g2_pin(self):
        gx, gy = self.V.g2_xy
        pn = self.c["writer_drive"]["pin"]
        w = cyl(gx, gy, pn["d"] / 2, *pn["z"]).faces(">Z or <Z").chamfer(0.2)
        return w.cut(cyl(gx, gy, 5, pn["z"][0] - 1, pn["flat_z_top"]).cut(self._d_shape(5, pn["d"] / 2 - pn["flat"], pn["z"][0] - 2, pn["flat_z_top"] + 1)))

    def oneway(self):
        o = self.c["writer_drive"]["oneway"]
        return tube(o["d_in"] / 2 + o["clear"], o["d_out"] / 2 - o["clear"], 0.0, o["L"])

    def g1(self):
        V, wd = self.V, self.c["writer_drive"]
        g, o = wd["g1"], wd["oneway"]
        w = gear_poly(involute.external(V.z_g1, V.m, V.alpha, V.bl, 0.0, n_flank=8), *g["face"])
        w = w.union(tube(0, g["hub"]["r"], *g["hub"]["z"]))
        h0 = g["hub"]["z"][0]
        w = w.cut(tube(0, o["d_out"] / 2, h0 - 0.1, h0 + o["L"]))            # one-way A, from below
        return w.cut(tube(0, wd["shaft"]["d"] / 2 + 0.15, h0, g["hub"]["z"][1] + 0.1))

    def g2(self):
        """G2 (12 teeth, the input gears' tooth form) + arm + lock crescent + driving pin: one part, in its own
        frame (centre at the origin; the pose puts it at 45 deg, r 24). One-way C from below, on the steel pin."""
        V, wd = self.V, self.c["writer_drive"]
        g, o, ge = wd["g2"], wd["oneway"], wd["geneva"]
        w = gear_poly(involute.external(V.z_s, V.m, V.alpha, V.bl, 0.0, n_flank=8), *g["face"])
        w = w.union(tube(0, g["arm"]["r"], *g["arm"]["z"]))
        lk = shp(self.lock2d(), g["arm"]["z"][1] - 0.01, ge["z"][1])
        pin = cyl(V.gen.a, 0, ge["pin_d"] / 2, g["arm"]["z"][1] - 0.01, ge["z"][1]).faces(">Z").edges().fillet(0.4)
        w = w.union(rotz(lk.union(pin), V.pin_loc))
        f0 = g["face"][0]
        w = w.cut(tube(0, o["d_out"] / 2, f0 - 0.1, f0 + o["L"]))                 # one-way C, from below
        return w.cut(tube(0, wd["pin"]["d"] / 2 + 0.15, f0, wd["pin"]["z"][1] + 0.3))

    def rod(self):
        """One rigid part: flat end on the cam, round nose (radius 3), every outline edge rounded. The inner
        end forks round the cam (a jaw 0.1 over its top face and one 0.1 under its bottom face: the rod's
        up/down stop) and carries the horizontal tab the return spring hooks onto (a vertical hole). Printed
        on its side (the fork's outline on the bed)."""
        V, r = self.V, self.V.rod
        fk, rs, cam = r["fork"], V.rs, self.c["writer"]["cam"]
        h, nr = r["width"] / 2, r["nose_r"]
        uc = V.tip_rest - nr
        z0, z1 = r["z"]
        w = (cq.Workplane("XY").moveTo(V.r_base, -h).lineTo(uc, -h).threePointArc((V.tip_rest, 0), (uc, h))
             .lineTo(V.r_base, h).close().extrude(z1 - z0).translate((0, 0, z0)))
        w = w.faces(">Z").edges().fillet(r["edge_r"]).faces("<Z").edges().fillet(r["edge_r"])
        xb, t, g = V.r_base, fk["t"], fk["gap"]
        ct, cb = cam["z"][1] + g, cam["z"][0] - g                         # under the upper jaw, over the lower one
        xo = xb + t
        lower = [(fk["lower_x"], cb - t), (xo, cb - t), (xo, 0.0), (xb, 0.0), (xb, cb), (fk["lower_x"], cb)]
        g = V.rs_geom()
        tz0, tz1 = fk["tab_z"]
        xj = g["hole_rod"] + V.rs["hole_d"] / 2                            # the upper jaw starts past the hole
        upper = [(xj, ct), (xb, ct), (xb, 0.0), (xo, 0.0), (xo, ct), (xb, ct + t), (xb, tz1), (fk["tab_x"], tz1),
                 (fk["tab_x"], tz0), (xj, tz0)]
        for prof in (lower, upper):                                        # outer corners R0.5 (the ends in the rod are inside it)
            pg = Polygon(prof).buffer(-0.5, quad_segs=8).buffer(0.5, quad_segs=8).simplify(0.005)
            f = cq.Workplane("XZ", origin=(0, h, 0)).polyline([tuple(q) for q in np.array(pg.exterior.coords)[:-1]]).close().extrude(2 * h)
            w = w.union(f)
        return w.cut(cyl(g["hole_rod"], 0, rs["hole_d"] / 2, tz0 - 0.2, tz1 + 0.2))

    def _rs_pieces(self, defl=0.0):
        """Rod return spring as wire centre lines (cup frame, x along the rod): [(points (n, 3), weight per point)].
        Weight 0 moves with the cup's post, 1 with the rod; the body in between stretches."""
        V, rs = self.V, self.V.rs
        g = V.rs_geom()
        R, z = g["R"], g["z"]
        b0, b1 = g["body"]
        out = []
        for cx, wv, sg in ((g["cx_post"], 0.0, 1.0), (g["cx_rod"], 1.0, -1.0)):
            a = np.linspace(0, 2 * math.pi, 49)
            loop = np.c_[cx + sg * R * np.cos(a), np.zeros_like(a), z + R * np.sin(a)]     # starts at the side toward the body
            end = b0 if wv == 0.0 else b1
            lead = np.array([[cx + sg * R, 0, z], [end, 0, z]])
            out.append((loop, np.full(len(loop), wv)))
            out.append((lead, np.full(len(lead), wv)))
        rr = rs["od"] / 2 - rs["wire_d"] / 2
        n_turn = 11
        u = np.linspace(0, 1, n_turn * 24 + 1)
        a = 2 * math.pi * n_turn * u
        hel = np.c_[b0 + (b1 - b0) * u, rr * np.sin(a), z + rr * np.cos(a)]
        hel = np.r_[[[b0, 0, z]], hel, [[b1, 0, z]]]
        out.append((hel, np.r_[0.0, u, 1.0]))
        if defl:
            out = [(p + np.outer(w, [defl, 0, 0]), w) for p, w in out]
        return out

    def rod_spring(self, defl=0.0):
        """Solid for the CAD file and the check: the hook loops and leads as wire, the body as its envelope (a rod of the coil's OD)."""
        V, rs = self.V, self.V.rs
        g = V.rs_geom()
        rw = rs["wire_d"] / 2
        b0, b1 = g["body"][0], g["body"][1] + defl
        sol = [cq.Solid.makeCylinder(rs["od"] / 2, b1 - b0, cq.Vector(b0, 0, g["z"]), cq.Vector(1, 0, 0))]
        for cx in (g["cx_post"], g["cx_rod"] + defl):
            sol.append(cq.Solid.makeTorus(g["R"], rw, cq.Vector(cx, 0, g["z"]), cq.Vector(0, 1, 0)))
        for (p, _w) in self._rs_pieces(defl)[1:4:2]:
            for q0, q1 in zip(p[:-1], p[1:]):
                d = cq.Vector(*(q1 - q0))
                if d.Length > 1e-6:
                    sol.append(cq.Solid.makeCylinder(rw, d.Length, cq.Vector(*q0), d.normalized()))
        return cq.Workplane().add(cq.Compound.makeCompound(sol))

    def rod_spring_mesh(self, sides=8):
        """Triangle mesh of the wire (a tube round each centre line) and each vertex's weight."""
        rw = self.V.rs["wire_d"] / 2 * 1.25                                   # drawn a little thicker (0.25) to be seen
        tri, wt = [], []
        for p, w in self._rs_pieces():
            t = np.gradient(p, axis=0)
            t /= np.linalg.norm(t, axis=1)[:, None]
            ref = np.where(np.abs(t[:, 1:2]) < 0.9, [[0, 1, 0]], [[1, 0, 0]])
            n1 = np.cross(t, ref); n1 /= np.linalg.norm(n1, axis=1)[:, None]
            n2 = np.cross(t, n1)
            ang = np.linspace(0, 2 * math.pi, sides + 1)[:-1]
            ring = p[:, None, :] + rw * (np.cos(ang)[None, :, None] * n1[:, None, :] + np.sin(ang)[None, :, None] * n2[:, None, :])
            for i in range(len(p) - 1):
                for k in range(sides):
                    k1 = (k + 1) % sides
                    a, b, c, d = ring[i, k], ring[i + 1, k], ring[i + 1, k1], ring[i, k1]
                    tri += [[a, b, c], [a, c, d]]
                    wt += [[w[i], w[i + 1], w[i + 1]], [w[i], w[i + 1], w[i]]]
        return np.array(tri, float), np.array(wt, float)

    # ---- commit ring and its frame
    def ring(self):
        V, cm = self.V, self.V.cm
        rg = cm["ring"]
        z0, z1 = rg["z"]
        w = tube(*rg["r"], z0, z1)
        # thick up to the plate's underside, but for a pocket round the pin's root (open to the bore: no thin edge)
        tp, pn = rg["top"], cm["return_leaf"]["pin"]
        (r0, r1), (c0, c1), zt = rg["r"], tp["chamfer"], tp["z"]
        up = cq.Workplane("XZ").polyline([(r0, z1 - 0.01), (r1, z1 - 0.01), (r1, zt - c1), (r1 - c1, zt), (r0 + c0, zt), (r0, zt - c0)]).close().revolve(360, (0, 0, 0), (0, 1, 0))
        pk = Point(pn["r"], 0).buffer(tp["pocket_r"], quad_segs=24).union(sbox(0, -tp["pocket_r"], pn["r"], tp["pocket_r"]))
        w = w.union(up.cut(rotz(shp(pk, z1, zt + 1), pn["deg"])))
        # groove in the bottom face under each lock pin's peg
        gr = cm["groove"]
        ths = np.linspace(-0.6, V.theta(V.d_max()) + 0.6, 90)
        for a in V.angs:
            path = np.array([rot(a - t) @ np.array([V.R_lock - V.drop(t), 0.0]) for t in ths])
            g = LineString(path).buffer(gr["width"] / 2, quad_segs=12)
            w = w.cut(shp(g, z0 - 0.1, z0 + gr["depth"]))
        # a rim round the bore, down past the ribs' inner ends (inside the lock pins' reach, r 7.3)
        w = w.union(tube(r0, rg["rim"]["r"], rg["rim"]["z"], z0 + 0.01))
        # notches in the rim: the plate's hooks pass through them when the ring goes in turned by insert_deg
        hk = cm["hooks"]
        for a in V.angs:
            c_ = a + hk["deg_from_module"] - hk["insert_deg"]
            w = w.cut(sector(hk["notch_r"], rg["r"][1] + 0.5, c_ - hk["notch_half_deg"], c_ + hk["notch_half_deg"] + hk["wider_deg"], z0 - 0.1, zt + 0.1, 8))
        # teeth and their posts
        for s in V.st_angs:
            w = w.union(rotz(self.tooth(), s))
        # the pin the return leaf pushes (up through the plate's slot)
        pn = cm["return_leaf"]["pin"]
        a = math.radians(pn["deg"])
        w = w.union(cyl(pn["r"] * math.cos(a), pn["r"] * math.sin(a), pn["d"] / 2, z1 - 0.01, pn["z_top"]))
        return w

    def tooth(self):
        """The tooth the rod's nose pushes (station at angle 0) and its web to the ring, as one smooth body
        (a union, so no thin wedge): the face (the block minus the rod's path at every travel, taken into
        the ring's frame; no sliver under 1.6) up to the rod's top, then the same outline drawn in at 45
        degrees, merging into the web (a rounded sector up to the ring), and a 45-degree rib into the ring.
        Printed with the ring on the bed, nothing overhangs."""
        V, cm = self.V, self.V.cm
        tt, wb = cm["tooth"], cm["web"]
        r0, r1 = tt["r"]
        v0, v1 = tt["v"]
        zb, zr, zt = tt["z"][0], V.rod["z"][1] + tt["rod_over"], wb["z"][1]
        blk = Polygon([(r0, v0), (r1, v0), (r1, v1), (r0, v1)])
        ann = Polygon(np.vstack([[(r1 * math.cos(a), r1 * math.sin(a)) for a in np.linspace(-0.3, 0.8, 60)],
                                 [(r0 * math.cos(a), r0 * math.sin(a)) for a in np.linspace(0.8, -0.3, 60)]]))
        blk = blk.intersection(ann)
        sweep = [Polygon(V.rod_outline(d, inflate=tt["gap"], m=72) @ rot(-V.theta(d)).T).buffer(0)
                 for d in np.linspace(-0.2, V.d_max() + 0.2, 480)]
        cut = unary_union([unary_union([a, b]).convex_hull for a, b in zip(sweep[:-1], sweep[1:])])
        face = blk.difference(cut).buffer(-0.8).buffer(0.8)
        if face.geom_type != "Polygon":
            face = max(face.geoms, key=lambda g: g.area)
        face = face.simplify(0.01)
        pts = [tuple(p) for p in np.array(face.exterior.coords)[:-1]]
        w = cq.Workplane("XY").workplane(offset=zb).polyline(pts).close().extrude(zr - zb)
        w = w.union(cq.Workplane("XY").workplane(offset=zr - 0.01).polyline(pts).close().extrude(wb["z_full"] - zr, taper=45))
        # the web: a sector with rounded corners, from the rod's top into the ring
        ro = wb["r"][1] - 0.05                                              # just inside the ring's rim (no shared face)
        t = np.radians(np.linspace(wb["deg"][0], wb["deg"][1], 64))
        sec = Polygon(np.vstack([np.stack([ro * np.cos(t), ro * np.sin(t)], 1),
                                 np.stack([wb["r"][0] * np.cos(t[::-1]), wb["r"][0] * np.sin(t[::-1])], 1)]))
        sec = sec.buffer(-0.8, quad_segs=12).buffer(0.8, quad_segs=12).simplify(0.01)
        # its inner part is wider (the hooks and the lock pins' guides stand further out)
        wg = wb["wing"]
        tw = np.radians(np.linspace(wg["deg"][0], wg["deg"][1], 80))
        wing = Polygon(np.vstack([np.stack([wg["r_out"] * np.cos(tw), wg["r_out"] * np.sin(tw)], 1),
                                  np.stack([wb["r"][0] * np.cos(tw[::-1]), wb["r"][0] * np.sin(tw[::-1])], 1)]))
        sec = sec.union(wing.buffer(-0.8, quad_segs=12).buffer(0.8, quad_segs=12)).buffer(1.0, quad_segs=12).buffer(-1.0, quad_segs=12).simplify(0.01)
        t = tw
        web = shp(sec, zr, zt + 0.1)
        # below the plate's hooks the web is thicker outward (the cases stand clear there), back in at 45 degrees (2026-12-31)
        oo = wb["outer"]
        to = np.radians(np.linspace(wb["deg"][0], wb["deg"][1], 64))
        thick = Polygon(np.vstack([np.stack([oo["r"] * np.cos(to), oo["r"] * np.sin(to)], 1), np.stack([11.5 * np.cos(to[::-1]), 11.5 * np.sin(to[::-1])], 1)]))
        thick = thick.buffer(-0.8, quad_segs=12).buffer(0.8, quad_segs=12).simplify(0.01)
        lim = cq.Workplane("XZ").polyline([(0, zr), (oo["r"] + 0.1, zr), (oo["r"] + 0.1, oo["z"] - 0.1), (ro - 0.05, oo["z"] + oo["r"] - ro + 0.05),
                                           (0, oo["z"] + oo["r"] - ro + 0.05)]).close().revolve(360, (0, 0, 0), (0, 1, 0))
        web = web.union(shp(thick, zr, 9.0).intersect(lim))
        sec = sec.union(thick)
        cp = self.c["writer"]["cup"]                                        # clear the turret's cup (r to 11.5, z to 2.6): a 45-degree inner chamfer
        ri, zc = cp["r"][1] + wb["cup_gap"], wb["z_cone"]
        cone = cq.Workplane("XZ").polyline([(0, zr - 1), (ri, zr - 1), (ri, zc), (wb["r"][0] - 0.3, zc + ri - wb["r"][0] + 0.3),
                                            (0, zc + ri - wb["r"][0] + 0.3)]).close().revolve(360, (0, 0, 0), (0, 1, 0))
        w = w.union(web.cut(cone))
        # round the crease where the tooth's 45-degree top meets the web's walls (2026-12-16): a fillet of radius
        # crease_R tangent to both, built from slices 0.1 thick (finer than a printed layer)
        Rc, d = wb["crease_R"], wb["z_full"] - zr
        s_c = d + (math.sqrt(2) - 1) * Rc
        s_t = s_c - Rc / math.sqrt(2)
        n = max(4, int(math.ceil((s_c - s_t) / 0.1)))
        for k in range(n):
            sa, sb = s_t + (s_c - s_t) * k / n, s_t + (s_c - s_t) * (k + 1) / n
            e = Rc - math.sqrt(max(Rc * Rc - (s_c - 0.5 * (sa + sb)) ** 2, 0.0))
            band = sec.buffer(e, quad_segs=8).difference(sec).intersection(blk)
            if band.area > 1e-4:
                w = w.union(shp(band, zr + sa - 0.01, zr + sb))
        # the rib under the ring: 45 degrees from the web's inner face to r rib_r
        h, rd = wb["r"][0] - wb["rib_r"], wb["rib_drop"]
        rib = cq.Workplane("XZ").polyline([(wb["r"][0] + 0.5, zt - h - rd), (wb["r"][0] + 0.5, zt + 0.1), (wb["rib_r"], zt + 0.1), (wb["rib_r"], zt - rd),
                                           (wb["r"][0], zt - h - rd)]).close().revolve(360, (0, 0, 0), (0, 1, 0))
        w = w.union(rib.intersect(shp(sec.buffer(3).intersection(Polygon(np.vstack([[0, 0], np.stack([30 * np.cos(t), 30 * np.sin(t)], 1)]))).buffer(-0.8, quad_segs=12).buffer(0.8, quad_segs=12), zt - h - rd - 0.1, zt + 0.2)))
        return w

    def plate(self):
        V, p, cm = self.V, self.c["plate"], self.V.cm
        z0, z1 = p["z"]
        w = tube(p["r"][0], p["r"][1], z0, z1)
        sp = p["spigot"]
        w = w.union(tube(sp["r"][0], sp["r"][1], sp["z_bottom"], z0 + 0.01))
        hk = cm["hooks"]
        for a in V.angs:
            ah = a + hk["deg_from_module"]
            ha = math.degrees(hk["width"] / 2 / hk["r"][0])
            hb = hk["body_deg"]                                          # the body: wider than the lip on the station's side (the case is on the other)
            w = w.union(sector(hk["r"][0], hk["r"][1], ah - ha, ah + hb, hk["lip_z"][0], z1, 6))
            w = w.union(sector(hk["r"][1] - 0.5, hk["body_r"], ah - 1, ah + hb, hk["lip_z"][0], z1, 6))   # thicker where the case is away
            w = w.union(sector(p["r"][1] - 0.5, hk["r"][0] + 0.01, ah - ha, ah + hb, z0, z1, 6))     # plate -> hook
            w = w.union(sector(hk["lip_r"], hk["r"][1], ah - ha, ah + ha + hk["wider_deg"], *hk["lip_z"], 8))
        # the arms, the pads under the case ears and the outer ring (clamped between the tubes), one outline whose
        # inside corners are rounded R1.5 (2026-12-19)
        arm, hs = p["arm"], self.c["housing"]
        Rh, Ri = self._rb(), p["ring_r_in"]                              # the outer ring sits in the mid tube's rebate (centres the plate)
        g0 = Point(0, 0).buffer(p["r"][1], 256).union(Point(0, 0).buffer(Rh, 512).difference(Point(0, 0).buffer(Ri, 512)))
        w = w.union(tube(Ri, Rh, z0, z1))
        hw = arm["width"] / 2
        for s_ in V.st_angs:
            w = w.union(rotz(box(p["r"][1] - 0.5, hs["r"][0] + 0.5, -hw, hw, z0, z1), s_))
            rt = arm["root"]                                             # as wide as the shelf from the hooks to the shelf's edge
            w = w.union(rotz(box(*rt["x"], -rt["half"], rt["half"], z0, z1), s_))
            g0 = g0.union(srot(sbox(rt["x"][0], -rt["half"], rt["x"][1], rt["half"]), s_, origin=(0, 0)))
            g0 = g0.union(srot(sbox(p["r"][1] - 0.5, -hw, hs["r"][0] + 0.5, hw), s_, origin=(0, 0)))
        pads = [pt for j in range(V.n) for pt in self._ear_points(j)]
        pr = hs["plate_pad"]["r"]
        pp = self._pad_pairs(pads)                                      # the two ears over one shelf share a pad and one oblong hole
        for (a_, b_) in pp:
            w = w.union(stadium(*a_, *b_, pr, z0, z1))
            g0 = g0.union(LineString([a_, b_]).buffer(pr, 256))
        fill = g0.buffer(1.5, quad_segs=32).buffer(-1.5, quad_segs=32).difference(g0).buffer(-0.02).buffer(0.02)
        for f in getattr(fill, "geoms", [fill]):                         # the inside corners, rounded R1.5 in plan
            if f.area > 0.01:
                w = w.union(shp(f.buffer(0.03).intersection(g0.buffer(1.5)).simplify(0.005), z0, z1))
        for d in hs["segments"]["mid"]["top"]["deg"]:
            w = w.cut(self._bolt_hole(d, z0 - 1, z1 + 1))
        hr = hs["case_ear"]["boss_r"] + hs["plate_pad"]["hole_clear"]    # the ears' bosses fit here: each case is held across the
        for (a_, b_) in pp:                                              # hole by its sides, and round the axis by the hole's far
            w = w.cut(stadium(*a_, *b_, hr, z0 - 1, z1 + 1))              # ends (one ear of each case at each end)
        # slot for the ring's pin: its theta = 0 end is the ring's stop (the leaf pushes the pin onto it)
        rl = cm["return_leaf"]
        pn = rl["pin"]
        r, rr = pn["r"], pn["d"] / 2 + rl["slot_clear"]
        a0 = math.radians(pn["deg"]) - (rl["slot_clear"] - rl["stop_gap"]) / r
        a1 = math.radians(pn["deg"] + max(V.theta(V.d_max()), cm["hooks"]["insert_deg"]) + 1.5)   # as far as the ring is turned to go in
        arc = LineString([(r * math.cos(t), r * math.sin(t)) for t in np.linspace(a0, a1, 40)]).buffer(rr, quad_segs=12)
        w = w.cut(shp(arc, z0 - 0.1, z1 + 0.1))
        # the leaf's root clamp (one with the plate): two jaws and a bridge over the leaf
        cl = rl["clamp"]
        yc, h = V.rl_free, rl["t"] / 2 + rl["gap"]
        zl0, zl1 = rl["z0"], rl["z0"] + rl["b"]
        blk = box(cl["x"][0], cl["x"][1], yc - h - cl["t"], yc + h + cl["t"], z1 - 0.01, zl1 + 0.05 + 1.5)
        blk = blk.cut(box(cl["x"][0] - 0.1, cl["x"][1] + 0.1, yc - h, yc + h, zl0 - 0.05, zl1 + 0.05))
        x, y, _z, a = ring_leaf_root(V)
        w = w.union(rotz(blk, a).translate((x, y, 0)))
        return w

    def lock_pin(self):
        """Radial frame, locked. Body 3 x 3, peg (d 3) up into the ring's groove, blade 1.6 high into the fork."""
        V, lp = self.V, self.V.lp
        z0, z1 = lp["z"]
        bl = lp["blade"]
        tip = lp["tip_locked"]
        x_in = V.R_lock - lp["inner_from_peg"]
        a = lp["size"] / 2
        body = box(x_in, tip - bl["length"], -a, a, z0, z1).edges("|X").fillet(0.5)
        zc = (z0 + z1) / 2
        blade = box(tip - bl["length"] - 0.5, tip, -bl["width"] / 2, bl["width"] / 2, zc - bl["height"] / 2, zc + bl["height"] / 2)
        peg = cyl(V.R_lock, 0, lp["peg"]["d"] / 2, z1 - 0.01, lp["peg"]["z"][1])
        return body.union(blade).union(peg)

    # ---- module
    def case(self):
        mo, V = self.mo, self.V
        c = mo["case"]
        w = tube(*c["r"], *c["z"])
        cd = mo["case_disc"]
        disc = tube(*cd["r"], *cd["z"])
        fr = mo["fork_rail"]
        disc = disc.cut(sector(fr["r"][0] - 0.3, cd["r"][1] + 0.1, *fr["cut_deg"], cd["z"][0] - 0.1, cd["z"][1] + 0.1))
        dg = mo["dogs"]
        disc = disc.union(dogs(dg["n"], dg["r"][0], dg["r"][1], dg["tooth_deg"], 0.0, cd["z"][0] - dg["height"], cd["z"][0] + 0.01))
        # the disc's roots on the wall, above and below: a turned fillet (2026-12-16); the fork rail's cut goes through it too
        Rf, rw = mo["case_disc_root_R"], c["r"][0]
        t = np.linspace(0, math.pi / 2, 13)
        for zc, sg in ((cd["z"][1], 1), (cd["z"][0], -1)):
            arc = [(rw - Rf + Rf * math.sin(a), zc + sg * (Rf - Rf * math.cos(a))) for a in t]      # (rw - Rf, zc) .. (rw, zc + sg Rf)
            prof = [(rw + 0.03, zc - sg * 0.03)] + arc[::-1] + [(rw - Rf, zc - sg * 0.03)]
            fil = cq.Workplane("XZ").polyline(prof).close().revolve(360, (0, 0, 0), (0, 1, 0))
            disc = disc.union(fil.cut(sector(fr["r"][0] - 0.3, c["r"][1] + 0.1, *fr["cut_deg"], zc - 2, zc + 2)))
        w = w.union(disc)
        L = self.c["latch"]
        hb, hz = L["width"] / 2 + L["window"][0], L["height"] / 2 + L["window"][1]
        w = w.cut(box(-c["r"][1] - 0.5, -c["r"][0] + 0.5, -hb, hb, -hz, hz))
        lp = self.c["lock_pin"]
        nz = mo["nose"]
        w = w.cut(box(-c["r"][1] - 0.5, -c["r"][0] + 0.5, -nz["y_wall"][0], nz["y_wall"][0], nz["floor_z"][1], lp["z"][1] + 0.3))
        # the lock pin's guide on the outside of the case (toward the forearm axis)
        x0, x1 = nz["x"]
        for sg in (1, -1):
            y0, y1 = sorted((sg * nz["y_wall"][0], sg * nz["y_wall"][1]))
            w = w.union(box(x0, x1, y0, y1, nz["floor_z"][0], nz["top_z"]).intersect(tube(0, c["r"][1] + 4, -30, 30)))
        w = w.union(box(x0, x1, -nz["y_wall"][1], nz["y_wall"][1], *nz["floor_z"]))
        # two ears (2026-12-19) on the face-2 bulkhead's pads: one M2 x 25 each clamps the drum bracket's pillar, the
        # ear and the pad (nut under the pad)
        ea = self.c["housing"]["case_ear"]
        hole = self.c["housing"]["bolt"]["hole"] / 2
        for sg in (1, -1):
            bx, by = ea["x"], sg * ea["y"]
            L = math.hypot(bx, by)
            wx, wy = bx / L * (c["r"][1] - 0.6), by / L * (c["r"][1] - 0.6)
            ear = stadium(wx, wy, bx, by, ea["r"], *ea["z"]).cut(tube(0, c["r"][0], ea["z"][0] - 1, ea["z"][1] + 1))
            boss = cyl(bx, by, ea["boss_r"], self.c["plate"]["z"][0], ea["z"][0] + 0.01)      # into the plate's pad hole, on the shelf
            w = w.union(ear).union(boss).cut(cyl(bx, by, hole, self.c["plate"]["z"][0] - 1, ea["z"][1] + 1))
        return w

    @staticmethod
    def _pad_pairs(pads):
        """Pairs of ear points closer than 8 (two cases' ears over one shelf); a lone point pairs with itself."""
        out, used = [], set()
        for i, a in enumerate(pads):
            if i in used:
                continue
            k = min((k for k in range(len(pads)) if k != i and k not in used), key=lambda k: math.dist(a, pads[k]), default=None)
            if k is not None and math.dist(a, pads[k]) < 8.0:
                used |= {i, k}
                out.append((a, pads[k]))
            else:
                used.add(i)
                out.append((a, (a[0] + 1e-3, a[1])))
        return out

    def _ear_points(self, j):
        """World (x, y) of module j's two ear bolts."""
        ea = self.c["housing"]["case_ear"]
        a = math.radians(self.V.angs[j])
        out = []
        for sg in (1, -1):
            x, y = self.V.Rm + ea["x"], sg * ea["y"]
            out.append((x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a)))
        return out

    def _gear(self, z0, z1):
        V = self.V
        g = self.c["gears"]
        return gear_poly(involute.external(V.z_s, V.m, V.alpha, V.bl, 0.0, x=g["shift_small"], s_tip_min=g["tip_min"], n_flank=8), z0, z1)

    def input(self):
        """Input gear (12 teeth, m 1) + shaft + the input dog disc with its 10 teeth: one part.
        The same part is the power pinion."""
        V, mo = self.V, self.mo
        f = self.c["gears"]["small_face"]
        idc = mo["input_disc"]
        w = self._gear(*f).union(tube(0, idc["shaft_r"], f[1] - 0.01, idc["z"][0] + 0.01))
        w = w.union(tube(idc["r"][0], idc["r"][1], *idc["z"]))
        dg = mo["dogs"]
        w = w.union(dogs(dg["n"], dg["r"][0], dg["r"][1], dg["tooth_deg"], V.dog_in_phase, idc["z"][1] - 0.01, idc["z"][1] + dg["height"]))
        ls = self.c["power"]["layshaft"]                               # the layshaft's hole (the pinion); the input gears keep it empty
        rot = math.degrees(V.c_lay - V.c_pin)                          # the layshaft turns with the layshaft gear: its flats in this part's frame
        return w.cut(dd_bore(ls["d"] / 2 + ls["bore_clear"], ls["d"] / 2 - ls["flat"] + ls["bore_clear"], f[0] - 0.1, ls["z"][1] + 0.1, rot))

    # ---- collars: what keeps the parts on the shafts from sliding along them (2026-12-31)
    def _c_collar(self, out, boss_r, zt, top=True):
        """A flange (outline out) and a boss on it, with the slot for a 6 mm shaft open to +x, bevelled below (and above:
        top) for the shaft's rounded roots. The outlines are rounded after the slot is cut: no thin tips at its mouth."""
        c = self.c["collars"]["input"]
        (z0, z1), r, k = c["flange"]["z"], c["bore_r"], c["chamfer"]
        axis = LineString([(0, 0), (20.0, 0)])

        def cut(g, q):
            g = g.difference(axis.buffer(q, quad_segs=32)).buffer(-0.8, quad_segs=12).buffer(0.8, quad_segs=12)
            return max(getattr(g, "geoms", [g]), key=lambda t: t.area).simplify(0.004)
        boss = Point(0, 0).buffer(boss_r, 128)
        out = out.difference(sbox(math.sqrt(boss_r ** 2 - r ** 2) - 1.4, -r - 2.4, 20, r + 2.4))     # at the mouth no wider than the boss: the bevel needs its height
        w = shp(cut(out, r), z0, z1).union(shp(cut(boss, r), z1 - 0.01, zt))
        n = max(1, int(round(k / 0.1)))                                # slices 0.1 thick (finer than a printed layer)
        for i in range(n):
            s0, s1 = k * i / n, k * (i + 1) / n
            o = axis.buffer(r + k - s0, quad_segs=32)
            w = w.cut(shp(o, z0 + s0 - (1 if i == 0 else 0), z0 + s1))
            if top:
                w = w.cut(shp(o, zt - s1, zt - s0 + (1 if i == 0 else 0)))
        return w

    def _pinion_collar2d(self):
        """Outline in the pinion's frame (x away from the forearm axis): a disc and two arms to the neighbouring modules'
        collars, whose plugs they bear on."""
        c, q = self.c["collars"]["pinion"], self.c["collars"]["input"]["plug"]["r"]
        a = math.radians(180.0 / self.V.n)
        m = [(self.V.Rm * (math.cos(a) - 1), sg * self.V.Rm * math.sin(a)) for sg in (1, -1)]
        g = LineString([m[0], (0, 0), m[1]]).buffer(c["arm_half"], quad_segs=24).union(Point(0, 0).buffer(c["r"], 96))
        for p in m:
            g = g.difference(Point(p).buffer(q + c["clear"], 128))
        g = max(getattr(g, "geoms", [g]), key=lambda t: t.area)
        return g.buffer(-0.76, quad_segs=12).buffer(0.76, quad_segs=12).buffer(1.0, quad_segs=12).buffer(-1.0, quad_segs=12)

    def input_collar(self):
        """Between the case's bottom end and the ring gear / input gear (module frame): a C, slipped onto the input
        gear's shaft from the side; its plug sits in the case and is the shaft's lower bearing."""
        c, V = self.c["collars"]["input"], self.V
        fl, pg, lb = c["flange"], c["plug"], c["lobe"]
        g = [Point(0, 0).buffer(fl["r"], 128)]
        for sg in (1, -1):
            a = math.radians(sg * lb["deg"])
            q = lb["r"] - lb["tip_r"]
            g.append(LineString([(0.6 * q * math.cos(a), 0.6 * q * math.sin(a)), (q * math.cos(a), q * math.sin(a))]).buffer(lb["tip_r"], quad_segs=24))
        out = unary_union(g).buffer(0.8, quad_segs=16).buffer(-0.8, quad_segs=16)
        h = 180.0 / V.n                                                # room for the pinion's collar on either side (all four alike)
        arm = self._pinion_collar2d().buffer(self.c["collars"]["pinion"]["clear"] - 0.02, quad_segs=12)
        for sg in (1, -1):
            t = math.radians(sg * h)
            g_ = srot(arm, sg * h, origin=(0, 0))
            out = out.difference(stra(g_, V.Rm * (math.cos(t) - 1), V.Rm * math.sin(t)))
        out = out.union(Point(0, 0).buffer(pg["r"], 128)).buffer(-0.76, quad_segs=12).buffer(0.76, quad_segs=12)
        return self._c_collar(out, pg["r"], pg["z_top"])

    def pinion_collar(self):
        """On the pinion's shaft, its arms under the two neighbouring cases' bottom ends: the pinion cannot rise off the layshaft."""
        c = self.c["collars"]["pinion"]
        return self._c_collar(self._pinion_collar2d(), c["boss_r"], c["boss_z"], top=False)

    def lay_collar(self):
        """On the layshaft, between its gear and the writer motor's bulkhead; the flange reaches over the centre gear's teeth."""
        c = self.c["collars"]["lay"]
        z0, z1 = c["z"]
        w = tube(0, c["r"][1], z0, z1).union(tube(0, c["flange"]["r"], z0, z0 + c["flange"]["t"]))
        return w.cut(tube(0, c["r"][0], z0 - 1, z1 + 1))

    # ---- the power train (motor, gearhead, transfer gears, layshaft) and the writer motor
    def _transfer(self, z, phase_deg, bore_r, flat_r, hub=None):
        V, t = self.V, self.c["power"]["transfer"]
        w = gear_poly(involute.external(z, V.m, V.alpha, V.bl, math.radians(phase_deg), n_flank=8), *t["z"])
        z0 = t["z"][0]
        if hub:
            w = w.union(tube(0, hub["r"], *hub["z"]))
            z0 = min(z0, hub["z"][0])
        return w.cut(dd_bore(bore_r, flat_r, z0 - 0.1, t["z"][1] + 2))          # double-D: the torque goes into the flats

    def transfer_center(self):
        pw = self.c["power"]
        s = pw["gearhead"]["shaft"]
        return self._transfer(pw["transfer"]["z_center"], 0.0, s["d"] / 2 + 0.05, s["d"] / 2 - s["flat"] + 0.05, pw["transfer"]["hub"])

    def transfer_lay(self):
        pw = self.c["power"]
        ls = pw["layshaft"]                                            # the layshaft is an M5 bolt: its hex head drives this gear
        bt, hb = ls["bolt"], ls["hub"]
        V, t = self.V, pw["transfer"]
        w = gear_poly(involute.external(pw["transfer"]["z_lay"], V.m, V.alpha, V.bl, 0.0, n_flank=8), *t["z"])
        w = w.union(tube(0, hb["r"], hb["z"][0], hb["z"][1] + 0.01))
        w = w.cut(tube(0, ls["d"] / 2 + ls["bore_clear"], hb["z"][0] - 0.1, t["z"][1] + 0.1))
        return w.cut(hexagon(bt["head_af"] + bt["pocket_clear"], hb["z"][0] - 0.1, bt["under_head_z"] + 0.05))

    def layshaft(self):
        """An M5 hex bolt (partly threaded; the thread drawn as plain): head down in the layshaft gear's hex pocket,
        the top end filed to two flats (double-D) inside the pinion."""
        ls = self.c["power"]["layshaft"]
        bt, r = ls["bolt"], ls["d"] / 2
        zu = bt["under_head_z"]
        w = tube(0, r, zu - 0.01, zu + bt["L"]).faces(">Z").chamfer(0.3)
        w = w.union(hexagon(bt["head_af"], zu - bt["head_k"], zu).edges("not |Z").chamfer(0.3))
        for z0, z1 in ls["flat_zones"]:
            w = w.cut(tube(0, r + 1, z0, z1).cut(box(-(r - ls["flat"]), r - ls["flat"], -r - 2, r + 2, z0 - 1, z1 + 1)))
        return w

    def gearhead_shaft(self):
        """The gearhead's output shaft (turns with the centre transfer gear): two flats from just above the pilot."""
        g = self.c["power"]["gearhead"]
        s, z0 = g["shaft"], g["z1"] + g["pilot"]["h"]
        r = s["d"] / 2
        w = tube(0, r, z0, g["z1"] + s["L"]).faces(">Z").chamfer(0.3)
        return w.cut(tube(0, r + 1, z0 - 0.1, g["z1"] + s["L"] + 1).cut(box(-(r - s["flat"]), r - s["flat"], -r - 2, r + 2, z0 - 1, g["z1"] + s["L"] + 2)))

    def power_motor(self):
        m = self.c["power"]["motor"]
        z0 = m["z1"] - m["L"]
        w = tube(0, m["d"] / 2, z0, m["z1"]).faces(">Z or <Z").edges().fillet(1.5)
        w = w.union(tube(0, m["boss"]["d"] / 2, m["z1"] - 0.01, m["z1"] + m["boss"]["h"]))
        w = w.union(tube(0, m["d"] / 2 * 0.3, z0 - 2.5, z0 + 0.01))            # the brush end's bearing boss
        return w.union(tube(0, m["shaft"]["d"] / 2, m["z1"] + m["boss"]["h"] - 0.01, m["z1"] + m["boss"]["h"] + m["shaft"]["L"]))

    def gearhead(self):
        g = self.c["power"]["gearhead"]
        z0 = g["z1"] - g["L"]
        w = tube(0, g["d"] / 2, z0, g["z1"]).faces(">Z").edges().chamfer(1.0)
        m = self.c["power"]["motor"]                                   # the input socket: the motor's shaft (its pinion) goes in
        w = w.cut(tube(0, m["shaft"]["d"] / 2 + 0.3, z0 - 0.1, m["z1"] + m["boss"]["h"] + m["shaft"]["L"] + 0.5))
        sc = g["screws"]
        for k in range(sc["n"]):                                         # the output face's M3 tapped holes
            a = math.radians(sc["deg0"] + 360.0 * k / sc["n"])
            w = w.cut(cyl(sc["pcd"] / 2 * math.cos(a), sc["pcd"] / 2 * math.sin(a), 1.5, g["z1"] - sc["tap_depth"], g["z1"] + 0.1))
        return w.union(tube(0, g["pilot"]["d"] / 2, g["z1"] - 0.01, g["z1"] + g["pilot"]["h"]))   # the output face's pilot (provisional); the shaft is gearhead_shaft

    def writer_motor(self):
        wm = self.c["power"]["writer_motor"]
        bx, by = wm["body"]
        z0 = wm["z1"] - wm["L"]
        w = cq.Workplane("XY").rect(bx, by).extrude(wm["L"]).translate((0, 0, z0)).edges("|Z").fillet(1.0)
        w = w.intersect(tube(0, bx / 2 + 0.01, z0 - 1, wm["z1"] + 1).union(box(-bx, bx, -by / 2, by / 2, z0 - 1, wm["z1"] + 1)))
        enc = box(-bx / 2 + 0.5, bx / 2 - 0.5, -by / 2 - 0.5, by / 2 + 0.5, z0 - wm["enc_L"], z0 - wm["enc_L"] + 1.0)   # the encoder board
        w = w.union(enc).union(tube(0, 2.0, z0 - wm["enc_L"] + 0.99, z0 + 0.01))                                         # magnet disc and back shaft
        s = wm["shaft"]
        sh = tube(0, s["d"] / 2, wm["z1"] - 0.01, wm["z1"] + s["L"]).cut(box(s["d"] / 2 - 0.5, 3, -3, 3, wm["z1"] + 1.0, wm["z1"] + s["L"] + 1))
        for x in (wm["screws_x"], -wm["screws_x"]):                      # the gearbox face's M1.6 tapped holes
            w = w.cut(cyl(x, 0, 0.8, wm["z1"] - self.c["writer_drive"]["screw"]["tap_depth"], wm["z1"] + 0.1))
        return w.union(sh)

    def ring_gear(self):
        V, rg = self.V, self.c["gears"]["ring_gear"]
        hole = involute.internal_hole(V.z_r, V.m, V.alpha, V.bl, 0.0, x=self.c["gears"]["shift_small"], n_flank=6, n_arc=3)
        return tube(0, rg["r_outer"], *rg["z"]).cut(gear_poly(hole, rg["z"][0] - 0.1, rg["z"][1] + 0.1, internal=True))

    def output(self):
        """Output shaft (round journal, tri-lobe where the sleeve slides, round through the case
        disc) and the drum on top: one part."""
        mo = self.mo
        sh, dr = mo["shaft"], mo["drum"]
        w = tube(0, sh["journal_r"], sh["journal_z"][0] + 0.1, sh["journal_z"][1] + 0.01)
        w = w.union(poly(trilobe(sh["trilobe_r0"], sh["trilobe_e"]), sh["trilobe_z"][0], sh["trilobe_z"][1]))
        w = w.union(tube(0, sh["r"], sh["trilobe_z"][1] - 0.01, dr["z"][0] + 0.01))
        core = dr["r"] - 0.25
        w = w.union(tube(0, core, *dr["z"]))
        w = w.union(tube(0, dr["flange_r"], dr["z"][0], dr["z"][0] + dr["flange_t"]))
        w = w.union(tube(0, dr["flange_r"], dr["z"][1] - dr["flange_t"], dr["z"][1]))
        bk = mo["bracket"]
        w = w.union(tube(0, sh["top_journal_r"], dr["z"][1] - 0.01, bk["z"][1]))
        for h in self.anchor_holes():
            w = w.cut(h)
        return w

    def anchor_holes(self):
        """The tendon's two holes in the drum (tendon_anchor): flared mouth, inward run, up, out the top.
        A list of simple solids, cut one at a time: fused into one tool, OCC left the cylinder's end disc
        inside the hole at the bend (a sheet across the wire's path, found by the tendon check)."""
        an = self.mo["anchor"]
        r = an["hole_r"]
        V3 = cq.Vector
        out = []
        for a in tendon_anchor(self.V):
            A, M, K, Q = (np.array(a[k], float) for k in ("A", "M", "K", "Q"))
            d = np.array(a["dir_in"])
            pts = [A - 0.8 * d, M, K, Q + (Q - K) * 0.6 / (Q[2] - K[2])]           # out through the top along its own slant
            for p, q in zip(pts[:-1], pts[1:]):
                v = q - p
                out.append(cq.Solid.makeCylinder(r, float(np.linalg.norm(v)), V3(*p), V3(*(v / np.linalg.norm(v)))))
            out += [cq.Solid.makeSphere(r, V3(*p), angleDegrees1=-90, angleDegrees2=90) for p in (M, K)]
            fl = an["flare"]          # the mouth: a cone from r_flare at the surface, straight in (normal to the core):
            er = np.r_[A[:2] / np.linalg.norm(A[:2]), 0.0]        # along the hole it left a 26 deg feather edge ahead of the hole
            k = (fl["r"] - r) / fl["depth"]
            out.append(cq.Solid.makeCone(fl["r"] + 0.3 * k, r, fl["depth"] + 0.3, V3(*(A + 0.3 * er)), V3(*(-er))))
        return out

    def sleeve(self):
        mo = self.mo
        s, dg = mo["sleeve"], mo["dogs"]
        z0, z1 = s["z_off"]
        h = dg["height"]
        w = tube(0, s["r"], z0 + h, z1 - h)
        w = w.union(dogs(dg["n"], dg["r"][0], dg["r"][1], dg["tooth_deg"], 180.0 / dg["n"], z0, z0 + h + 0.01))
        w = w.union(dogs(dg["n"], dg["r"][0], dg["r"][1], dg["tooth_deg"], 180.0 / dg["n"], z1 - h - 0.01, z1))
        sh = mo["shaft"]
        w = w.cut(poly(trilobe(sh["trilobe_r0"] + 0.1, sh["trilobe_e"]), z0 - 0.1, z1 + 0.1))
        g = s["groove"]
        return w.cut(tube(g["r"], s["r"] + 0.1, g["z"] - g["half"], g["z"] + g["half"]))

    def shifter(self):
        mo = self.mo
        sh, rl, g = mo["shifter"], mo["fork_rail"], mo["sleeve"]["groove"]
        za = (g["z"] - sh["half"], g["z"] + sh["half"])
        w = sector(sh["r"][0], sh["r"][1], 135, 315, *za)
        return w.union(sector(sh["r"][0], rl["r"][1], *sh["stem_deg"], *za, 16))

    def fork(self):
        """Rail along the case wall on the -y side (a window for the shifter's stem), the pad with
        the two notches (OFF, ON) for the lock pin's blade, and the tab the preselect springs hold."""
        mo = self.mo
        rl, pd, nt, g = mo["fork_rail"], mo["fork_pad"], mo["fork_notch"], mo["sleeve"]["groove"]
        sh = mo["shifter"]
        z_win = (g["z"] - rl["window_half"], g["z"] + rl["window_half"])
        z_bot = z_win[0] - 1.5
        z_top = pd["z"][0] + 1.6
        w = sector(rl["r"][0], rl["r"][1], *rl["deg"], z_bot, z_top)
        w = w.cut(sector(rl["r"][0] - 0.1, rl["r"][1] + 0.1, sh["stem_deg"][0] - 1.5, sh["stem_deg"][1] + 1.5, *z_win, 16))
        lim = tube(0, rl["r"][1], pd["z"][0] - 1, pd["z"][1] + 1)
        pad = box(pd["x"][0], pd["x"][1], -pd["y"], pd["y"], *pd["z"])
        bridge = sector(rl["r"][0], rl["r"][1], 160, rl["deg"][0] + 1, pd["z"][0], z_top)
        gu = pd["gusset"]                                              # the rail's top end, held over its whole width
        gus = box(pd["x"][0] - 1, gu["x_max"], gu["y_min"], -pd["y"] + 0.5, *pd["z"]).intersect(sector(5.0, rl["r"][1], 170, rl["deg"][1], pd["z"][0], pd["z"][1]))
        w = w.union(pad.intersect(lim)).union(bridge).union(gus)
        # the column that holds the C leaf's tip: lower jaw with a ridge, upper jaw (cap) with a ridge,
        # joined by a wall beyond the tip's tongue (+y)
        fc, cs = mo["fork_column"], mo["c_spring"]
        x0, x1 = fc["x"]
        zt, ht = cs["z_tip"], cs["t"] / 2 + fc["gap"]
        rr, RR = fc["ridge_r"], fc["ridge_R"]                             # ridge height, radius of its crown
        zl = zt - ht - rr                                                  # lower jaw's face (crest at zl + rr)
        zu = zt + ht + rr
        col = box(x0, x1, fc["y"][0], fc["y"][1], pd["z"][1] - 0.01, zl)
        # each ridge is a low arch cut from a cylinder of radius RR (not a thin round bump): 1.5 mm across at every point
        for zc, z0, z1 in ((zt - ht - RR, zl - 0.01, zt - ht), (zt + ht + RR, zt + ht, zu + 0.01)):
            arch = cq.Workplane("YZ").center(fc["ridge_y"], zc).circle(RR).extrude(x1 - x0).translate((x0, 0, 0))
            col = col.union(arch.intersect(box(x0, x1, fc["y"][0], fc["y"][1], z0, z1)))
        col = col.union(box(x0, x1, fc["y"][0], fc["y"][1], zu, zu + fc["cap_t"]))
        tongue_end = cs["tab"]
        xw = max(x0, -math.sqrt(rl["r"][1] ** 2 - fc["y"][1] ** 2) + 0.05)   # wall ends square inside the outer circle (no sliver)
        col = col.union(box(xw, x1, tongue_end + 0.2, fc["y"][1], zl - 0.01, zu + fc["cap_t"]))
        w = w.union(col.intersect(tube(0, rl["r"][1], -30, 40)))
        for zn in (nt["z_off"], nt["z_off"] + self.V.s_travel):
            w = w.cut(box(pd["x"][0] - 0.5, pd["x"][0] + nt["depth"], -nt["width"] / 2, nt["width"] / 2, zn - nt["height"] / 2, zn + nt["height"] / 2))
        return w

    def slider(self):
        """A thick plate along the case wall on the +y side (2.2 to 3.7): the round pin (one with it) runs
        in the button's cam slot; at the top two jaws hold the C leaf's root tongue."""
        mo, L, V = self.mo, self.c["latch"], self.V
        sl, cs = mo["slider"], mo["c_spring"]
        sp = L["slider_pin"]
        lim = tube(0, sl["y"][1], -30, 40)
        zr, ht = V.z_root0, cs["t"] / 2 + sl["clamp_gap"]
        x0, x1 = sl["x"]
        y0, y1 = sl["y"]
        w = box(x0, x1, y0, y1, sl["z_bottom"], zr - sl["under_c"])                      # under the leaf's arc (x > 0)
        tx0 = sl["top_x"][0]
        w = w.union(box(tx0, -0.05, y0, y1, zr - sl["under_c"] - 0.01, zr - ht))           # lower jaw (under the tongue, x < 0)
        w = w.union(box(tx0, -0.05, y0, y1, zr + ht, zr + ht + sl["cap_t"]))               # upper jaw
        w = w.union(box(tx0, -cs["tab"] - 0.2, y0, y1, zr - ht - 0.01, zr + ht + 0.01))     # wall beyond the tongue's end
        w = w.union(box(tx0, x0 + 0.01, y0, y1, sl["z_bottom"] + 6.0, zr - sl["under_c"]))   # widen the plate under the jaws
        w = w.intersect(lim)
        pin = (cq.Workplane("XZ").center(sp["x"], sp["z"]).circle(sp["d"] / 2).extrude(y0 - L["lug"]["y"][0] + 0.3)
               .translate((0, y0 + 0.01, 0)))
        return w.union(pin)

    # ---- steel leaf springs (sheet): solids for the CAD files and the check, meshes with per-vertex weights
    def c_spring(self, defl=0.0, n=72):
        """Module frame, slider OFF. A flat open ring (90 deg -> clockwise 270 deg) with a tongue at each end;
        defl lifts the tip by defl and the arc by defl x the beam's shape (for the check)."""
        V, cs = self.V, self.mo["c_spring"]
        R, w2, t = cs["R"], cs["w"] / 2, cs["t"]
        zr = V.z_root0
        ri, ro = R - w2, R + w2
        sh = np.interp(np.linspace(0, 1, n + 1), V.cs.s / V.cs.phi, V.cs.shape)
        a0 = math.radians(cs["root_deg"])
        ph = math.radians(cs["arc_deg"])
        parts = [box(-cs["tab"], 0.0, ri, ro, zr - t / 2, zr + t / 2)]                  # root tongue (toward -x)
        for k in range(n):
            u0, u1 = k / n, (k + 1) / n
            tt = np.linspace(a0 - ph * u0, a0 - ph * u1, 4)
            pts = np.vstack([np.stack([ro * np.cos(tt), ro * np.sin(tt)], 1), np.stack([ri * np.cos(tt[::-1]), ri * np.sin(tt[::-1])], 1)])
            dz = defl * 0.5 * (sh[k] + sh[k + 1])
            parts.append(poly(pts, zr - t / 2 + dz, zr + t / 2 + dz))
        ae = a0 - ph                                                                       # tip end (180 deg)
        ex, ey = math.cos(ae), math.sin(ae)                                                # radial at the tip
        tx, ty = math.sin(ae), -math.cos(ae)                                               # clockwise tangent at the tip
        tip = [(ri * ex, ri * ey), (ro * ex, ro * ey), (ro * ex + cs["tab"] * tx, ro * ey + cs["tab"] * ty), (ri * ex + cs["tab"] * tx, ri * ey + cs["tab"] * ty)]
        parts.append(poly(tip, zr - t / 2 + defl, zr + t / 2 + defl))
        if defl == 0.0:
            out = parts[0]
            for q in parts[1:]:
                out = out.union(q)
            return out
        return cq.Workplane().add(cq.Compound.makeCompound([q.val() for q in parts]))

    def c_spring_mesh(self, n=180):
        """Triangle mesh (module frame, slider OFF) and the weight of each vertex (0 root .. 1 tip)."""
        V, cs = self.V, self.mo["c_spring"]
        R, w2, t = cs["R"], cs["w"] / 2, cs["t"]
        zr = V.z_root0
        a0, ph, tab = math.radians(cs["root_deg"]), math.radians(cs["arc_deg"]), cs["tab"]
        sh = np.interp(np.linspace(0, 1, n + 1), V.cs.s / V.cs.phi, V.cs.shape)
        sec = []                                                                            # (inner xy, outer xy, weight)
        for u in np.linspace(1, 0, 4):                                                     # root tongue
            sec.append(((-tab * u, R - w2), (-tab * u, R + w2), 0.0))
        for k in range(n + 1):
            a = a0 - ph * k / n
            sec.append((((R - w2) * math.cos(a), (R - w2) * math.sin(a)), ((R + w2) * math.cos(a), (R + w2) * math.sin(a)), float(sh[k])))
        ae = a0 - ph
        tx, ty = math.sin(ae), -math.cos(ae)
        for u in np.linspace(0, 1, 4)[1:]:
            sec.append((((R - w2) * math.cos(ae) + tab * u * tx, (R - w2) * math.sin(ae) + tab * u * ty),
                        ((R + w2) * math.cos(ae) + tab * u * tx, (R + w2) * math.sin(ae) + tab * u * ty), 1.0))
        return _strip_mesh(sec, zr - t / 2, zr + t / 2, axis=2)

    def ring_leaf(self, defl=0.0, n=48):
        """Local frame (ring_leaf_root): x from the root along the leaf, y toward +theta; on edge (z = width)."""
        V, rl = self.V, self.V.rl
        yc, t = V.rl_free, rl["t"]
        z0, z1 = rl["z0"], rl["z0"] + rl["b"]
        xs = np.linspace(rl["clamp"]["x"][0], rl["L"] + rl["tip_over"], n + 1)
        if defl == 0.0:
            return box(xs[0], xs[-1], yc - t / 2, yc + t / 2, z0, z1)
        parts = []
        for k in range(n):                                  # piecewise linear along the bent centre line
            d0, d1 = defl * _leaf_w(xs[k], rl["L"]), defl * _leaf_w(xs[k + 1], rl["L"])
            parts.append(poly([(xs[k], yc - t / 2 + d0), (xs[k + 1], yc - t / 2 + d1), (xs[k + 1], yc + t / 2 + d1), (xs[k], yc + t / 2 + d0)], z0, z1))
        return cq.Workplane().add(cq.Compound.makeCompound([q.val() for q in parts]))

    def ring_leaf_mesh(self, n=60):
        V, rl = self.V, self.V.rl
        yc, t = V.rl_free, rl["t"]
        z0, z1 = rl["z0"], rl["z0"] + rl["b"]
        sec = [((x, z0), (x, z1), _leaf_w(x, rl["L"])) for x in np.linspace(rl["clamp"]["x"][0], rl["L"] + rl["tip_over"], n + 1)]
        return _strip_mesh(sec, yc - t / 2, yc + t / 2, axis=1)

    def pulley(self):
        """Guide pulley (a small bearing, 1 x 3 x 1.5): centred at the origin, axis along x."""
        pu = self.mo["pulley"]
        w = cq.Workplane("YZ").circle(pu["r"]).extrude(pu["width"]).translate((-pu["width"] / 2, 0, 0))
        return w.cut(cq.Workplane("YZ").circle(pu["axle_r"]).extrude(pu["width"] + 1).translate((-pu["width"] / 2 - 0.5, 0, 0)))

    def button(self):
        """Radial frame (x = distance from the forearm axis), OFF. A rounded bar, a bridge on its
        +y side, and the lug with the cam slot for the slider's pin."""
        V, L, mo = self.V, self.c["latch"], self.mo
        Rm = V.Rm
        x0 = L["b_off"]
        h = L["height"] / 2
        w = box(x0, x0 + L["length"], -L["width"] / 2, L["width"] / 2, -h, h).edges("|X").fillet(L["edge_r"])
        w = w.faces(">X").edges().fillet(0.8)
        lg, sp = L["lug"], L["slider_pin"]
        w = w.union(box(Rm + lg["bridge_x"][0], Rm + lg["bridge_x"][1], lg["bridge_y"][0], lg["bridge_y"][1], -h, h))
        u_max = L["bottom"] - L["b_off"] + 0.1
        us = np.linspace(-0.05, u_max, 50)
        path = np.array([[Rm + sp["x"] - u, sp["z"] + V.slider_off(L["b_off"] + u)] for u in us])
        rs = sp["d"] / 2 + lg["slot_clear"]
        slot = LineString(path).buffer(rs, quad_segs=12)
        lug2d = LineString(path).buffer(rs + lg["wall"], quad_segs=12)
        # filled down to the bar's underside (printed on it: no cantilever), and a high root on the bar's side
        lug2d = unary_union([lug2d, unary_union([stra(lug2d, 0, -dz) for dz in np.linspace(0.2, 9, 45)]).intersection(sbox(Rm - 20, -h, Rm + 20, 30)),
                             sbox(Rm + lg["bridge_x"][1] - 0.5, -h, Rm + lg["brace"]["x1"], lg["brace"]["z1"])]).simplify(0.004)
        lugw = None
        for g, sgn in ((lug2d, 1), (slot, -1)):
            pts = np.array(g.exterior.coords)[:-1]
            prof = (cq.Workplane("XZ").polyline([tuple(map(float, p)) for p in pts]).close()
                    .extrude(-(lg["y"][1] - lg["y"][0]) - (0.4 if sgn < 0 else 0)).translate((0, lg["y"][0] - (0.2 if sgn < 0 else 0), 0)))
            lugw = prof if lugw is None else lugw.cut(prof)
        lugw = lugw.intersect(box(Rm - 20, Rm + lg["x_max"], lg["y"][0] - 1, lg["y"][1] + 1, -h, 30))     # not below the bar
        w = w.union(lugw)
        # join the lug to the bridge
        w = w.union(box(Rm + lg["bridge_x"][1] - 0.5, Rm + lg["join_x1"], lg["join_y0"], lg["y"][1], -h, h)
                    .intersect(box(Rm - 20, Rm + 20, -10, 10, -h, h)))
        return w

    def bracket(self):
        """Top bearing of the output and the cheeks of the two guide pulleys (holes for steel pins of 1 mm)."""
        mo, V = self.mo, self.V
        bk, sh, pu = mo["bracket"], mo["shaft"], mo["pulley"]
        hs = self.c["housing"]
        ea, pl, dk, wb = hs["case_ear"], hs["pillar"], bk["deck"], bk["web"]
        z0, z1 = bk["z"]
        half = pu["width"] / 2 + pu["gap"]
        # one deck: over the drum, out over both pulleys' cheeks and to the two pillars (2026-12-30)
        disc = Point(0, 0).buffer(bk["r"], 128)
        pil = [Point(ea["x"], sg * ea["y"]).buffer(pl["r"], 64) for sg in (1, -1)]
        d_ = dk["R"]
        rect = sbox(-dk["x"][0] + d_, 0, dk["x"][1] - d_, dk["y"] - d_).buffer(d_, quad_segs=16)
        g0 = unary_union([unary_union([disc, rect, pil[0]]).convex_hull, unary_union([disc, pil[1]]).convex_hull])
        g0 = g0.buffer(2.0, quad_segs=16).buffer(-2.0, quad_segs=16).simplify(0.004)
        w = shp(g0, z0, z1)
        # the skirt: a tube on the case's top, open on the tendons' side; a wall from it to each pillar, down to the ear
        zb = mo["case"]["z"][1]
        w = w.union(sector(bk["r"] - bk["skirt_t"], bk["r"], *bk["skirt_deg"], zb, z0 + 0.01, 96))
        case_o = Point(0, 0).buffer(mo["case"]["r"][1] + ea["root_R"] + 0.25, 128)   # below the case's top: outside it and the ear's root fillet
        for sg in (1, -1):
            px, py = ea["x"], sg * ea["y"]
            q = LineString([(px * 0.55, py * 0.55), (px, py)]).buffer(wb["t"] / 2, cap_style=2)
            if sg > 0:                                                 # clear of the upper strand (x -5)
                q = Polygon([(-7.5, 4.5), (wb["x_max"], 6.2), (wb["x_max"], py), (wb["x_max"] - wb["t"], py)])
            q = q.difference(Point(0, 0).buffer(bk["r"] - bk["skirt_t"] + 0.2, 128))
            w = w.union(shp(q, zb + 0.05, z0 + 0.01))
            low = q.union(pil[0 if sg > 0 else 1]).difference(case_o).buffer(-0.8, quad_segs=8).buffer(0.8, quad_segs=8).simplify(0.004)   # no thin tips
            if not low.is_empty:
                w = w.union(shp(low, ea["z"][1] + 0.02, zb + 0.06))
            w = w.union(cyl(px, py, pl["r"], ea["z"][1] + 0.02, z1))
        w = w.cut(cyl(0, 0, sh["top_journal_r"] + bk["journal_clear"], z0 - 1, z1 + 1))
        for sg in (1, -1):
            w = w.cut(cyl(ea["x"], sg * ea["y"], hs["bolt"]["hole"] / 2, ea["z"][1] - 1, z1 + 1))
        an, dr = mo["anchor"], mo["drum"]                                 # the tendon's end knot (on the drum's top) turns under here
        w = w.cut(cyl(0, 0, an["r_exit"] + an["sleeve"]["r"] + 0.15, z0 - 0.1, dr["z"][1] + an["sleeve"]["h"] + 0.1))
        th = bk["tendon_hole"]
        for xl, _zc in pulley_spots(V):
            w = w.cut(stadium(xl, th["y"][0] + th["half"], xl, th["y"][1] - th["half"], th["half"], z0 - 1, z1 + 1))
        for xl, zc in pulley_spots(V):
            for sg in (1, -1):
                xa, xb = sorted((xl + sg * half, xl + sg * (half + (pu["cheek_t_out"] if xl > 0 and sg > 0 else pu["cheek_t"]))))
                yb, ya, zt = pu["y"] + pu["boss"], pu["y"] - pu["boss"], bk["z"][0] + 0.01
                prof = [(ya, zc - pu["boss"]), (yb, zc - pu["boss"]), (yb, zc), (max(yb, dk["y"] - dk["R"]), min(zt - 0.8, zc + 3.0)), (max(yb, dk["y"] - dk["R"]), zt), (ya - 1.3, zt), (ya, zt - 1.3)]
                w = w.union(cq.Workplane("YZ").polyline(prof).close().extrude(xb - xa).translate((xa, 0, 0)))   # wider at the root
            w = w.cut(cq.Workplane("YZ").center(pu["y"], zc).circle(pu["axle_r"]).extrude(2 * (half + pu["cheek_t"]) + (6 if xl < 0 else 2))
                      .translate((xl - half - pu["cheek_t"] - (5.5 if xl < 0 else 0.5), 0, 0)))                  # hole for the steel axle (pin 1 mm)
        return w


def _leaf_w(x, L):
    """Cantilever shape (1 at the load point x = L), straight beyond it, 0 in the clamp."""
    if x <= 0:
        return 0.0
    if x <= L:
        u = x / L
        return 0.5 * (3 * u * u - u ** 3)
    return 1.0 + 1.5 * (x - L) / L


def _strip_mesh(sec, c0, c1, axis):
    """Closed strip through cross sections sec = [(p_in, p_out, weight)] (2D points in the two axes other
    than `axis`), thickness from c0 to c1 along `axis`. Returns (triangles (m, 3, 3), weight per vertex (m, 3))."""
    def P(p, c):
        q = [p[0], p[1]]
        q.insert(axis, c)
        return q
    tri, wt = [], []
    def quad(a, b, c, d, wa, wb, wc, wd):
        tri.extend([[a, b, c], [a, c, d]]); wt.extend([[wa, wb, wc], [wa, wc, wd]])
    for (i0, o0, w0), (i1, o1, w1) in zip(sec[:-1], sec[1:]):
        quad(P(i0, c1), P(o0, c1), P(o1, c1), P(i1, c1), w0, w0, w1, w1)     # top
        quad(P(i0, c0), P(i1, c0), P(o1, c0), P(o0, c0), w0, w1, w1, w0)     # bottom
        quad(P(o0, c0), P(o1, c0), P(o1, c1), P(o0, c1), w0, w1, w1, w0)     # outer side
        quad(P(i0, c0), P(i0, c1), P(i1, c1), P(i1, c0), w0, w0, w1, w1)     # inner side
    for (i, o, w), sgn in ((sec[0], 1), (sec[-1], -1)):
        a, b, c, d = P(i, c0), P(o, c0), P(o, c1), P(i, c1)
        quad(*(a, b, c, d) if sgn > 0 else (a, d, c, b), w, w, w, w)
    return np.array(tri, float), np.array(wt, float)


PART_NAMES = ("plate", "ring", "lock_pin", "case", "input", "ring_gear", "output", "sleeve", "shifter", "fork", "slider",
              "button", "bracket", "cup", "cam", "rod", "c_spring", "ring_leaf", "rod_spring", "pulley",
              "transfer_center", "transfer_lay", "layshaft", "gearhead_shaft", "power_motor", "gearhead", "writer_motor",
              "writer_plate", "screw", "coupling", "writer_shaft", "g1", "g2", "g2_pin", "oneway",
              "input_collar", "lay_collar", "pinion_collar",
              "housing_mid", "housing_writer", "housing_motor", "gear_plate", "bolt_m2x6", "bolt_m2x12", "bolt_m2x25", "nut_m2", "screw_m3")
STEEL_SHEET = ("c_spring", "ring_leaf")                     # spring steel, not printed
BOUGHT = ("pulley", "power_motor", "gearhead", "gearhead_shaft", "writer_motor", "layshaft", "rod_spring", "screw", "coupling", "writer_shaft", "g2_pin", "oneway",
          "bolt_m2x6", "bolt_m2x12", "bolt_m2x25", "nut_m2", "screw_m3")   # bought (bearing, motors, ground shaft)


def build_all(V):
    P = Parts(V)
    return {k: P.get(k) for k in PART_NAMES}


# ---------------------------------------------------------------------- check
GUIDES = [  # (moving, guide, max gap, what)
    ("ring", "plate", 0.32, "反映リング：隔壁の軸・受けのつめ"),
    ("lockpin_{j}", "case_{j}", 0.32, "ロックピン：ケースの案内"),
    ("lockpin_{j}", "ring", 0.32, "ロックピンの足：リングの溝"),
    ("button_{j}", "case_{j}", 0.32, "ボタン：ケースの穴"),
    ("slider_{j}", "case_{j}", 0.32, "予約スライダ：ケースの壁"),
    ("slider_{j}", "button_{j}", 0.22, "予約スライダのピン：ボタンの溝カム"),
    ("fork_{j}", "case_{j}", 0.32, "フォーク：ケースの壁"),
    ("shifter_{j}", "sleeve_{j}", 0.32, "シフタ：スリーブの溝"),
    ("sleeve_{j}", "output_{j}", 0.12, "スリーブ：出力軸（円弧三角形）"),
    ("output_{j}", "case_{j}", 0.17, "出力軸：ケースの爪の円板の穴"),
    ("input_{j}", "ringgear", 0.15, "入力歯車：リングギア"),
    ("pinion", "ringgear", 0.15, "動力のピニオン：リングギア"),
    ("tr_lay", "tr_center", 0.15, "受け渡しの歯車：中間軸の歯車と中心の歯車"),
    ("layshaft", "pinion", 0.06, "中間軸：ピニオンの穴"),
    ("layshaft", "tr_lay", 0.06, "中間軸：受け渡しの歯車の穴"),
    ("tr_center", "ghshaft", 0.06, "中心の歯車：ギアヘッドの出力軸"),
    ("g1", "g2", 0.15, "G1・G2 の噛み合い"),
    ("coupling", "wshaft", 0.06, "カップリング：中心軸"),
    ("coupling", "wmotor", 0.06, "カップリング：モーターの軸"),
    ("cup", "wshaft", 0.17, "ターレット（十字車の穴）：中心軸"),
    ("oneway_a", "g1", 0.06, "ワンウェイA：G1 の穴"),
    ("oneway_c", "g2", 0.06, "ワンウェイC：G2 の穴"),
    ("oneway_c", "gpin", 0.06, "ワンウェイC：G2 のピン"),
    ("oneway_b", "cam", 0.06, "ワンウェイB：カムの穴"),
    ("layshaft", "wplate", 0.17, "中間軸：書き込みモーターの隔壁の穴"),
    ("tr_lay", "gplate", 0.17, "中間軸の歯車のハブ：ギアヘッドの隔壁の穴"),
    ("rod", "cup", 0.32, "押し棒：ターレットのカップ"),
    ("rod", "cam", 0.22, "押し棒：カム"),
    ("shifter_{j}", "fork_{j}", 0.12, "シフタの軸：フォークの窓（一緒に動く）"),
    ("icollar_{j}", "ringgear", 0.32, "入力歯車のカラー：リングギア"),
    ("icollar_{j}", "input_{j}", 0.17, "入力歯車のカラー：入力歯車の軸"),
    ("icollar_{j}", "case_{j}", 0.22, "入力歯車のカラー：ケース"),
    ("laycollar", "tr_lay", 0.32, "中間軸のカラー：中間軸の歯車"),
    ("laycollar", "tr_center", 0.32, "中間軸のカラー：中心の歯車"),
    ("laycollar", "wplate", 0.22, "中間軸のカラー：書き込みモーターの隔壁"),
    ("pincollar", "pinion", 0.17, "ピニオンのカラー：ピニオンの軸"),
    ("pincollar", "case_2", 0.22, "ピニオンのカラー：隣のケース（180°）"),
    ("pincollar", "case_3", 0.22, "ピニオンのカラー：隣のケース（270°）"),
    ("g1", "cup", 0.32, "G1 のハブ：十字車の下の面"),
    ("rspring", "rod", 0.25, "戻しの引きばね：押し棒の柱"),
    ("rspring", "cup", 0.25, "戻しの引きばね：カップの柱"),
    ("cspring_{j}", "slider_{j}", 0.06, "C形の板ばねの根元：スライダのあご"),
    ("cspring_{j}", "fork_{j}", 0.06, "C形の板ばねの先：フォークの山"),
    ("ringleaf", "ring", 0.06, "戻しの板ばね：リングのピン"),
    ("ringleaf", "plate", 0.06, "戻しの板ばねの根元：隔壁のあご"),
]
_W = {}


def _brep_cache_ok():
    srcs = [pathlib.Path(__file__), ROOT / "config" / "v2.yaml", ROOT / "orf" / "v2_mech.py", ROOT / "orf" / "involute.py"]
    t_src = max(p.stat().st_mtime for p in srcs)
    fs = [OUT / f"{k}.brep" for k in PART_NAMES]
    return all(f.exists() and f.stat().st_mtime > t_src for f in fs)


def save_breps(W):
    OUT.mkdir(parents=True, exist_ok=True)
    for k, w in W.items():
        w.val().exportBrep(str(OUT / f"{k}.brep"))


def load_or_build(V):
    """The parts as built by main (cad/out/*.brep, written after the build) when they are newer than the sources:
    the workers need not round every root again."""
    if _brep_cache_ok():
        return {k: cq.Workplane("XY").newObject([cq.Shape.importBrep(str(OUT / f"{k}.brep"))]) for k in PART_NAMES}
    return build_all(V)


def _init_worker(P0=None):
    if P0 is not None:
        _W["P0"] = P0
    V = V2()
    W = load_or_build(V)
    _W["V"], _W["shapes"] = V, {k: w.val() for k, w in W.items()}
    _W["P"] = Parts(V)
    _W["inst"] = {n: p for n, p, *_ in instance_list(V)}
    _W["group"] = {n: g for n, _p, _c, _a, g in instance_list(V)}


def _placed(name, pose, defl=None):
    part = _W["inst"][name]
    if defl is not None and part in DEFORM:
        sh = getattr(_W["P"], part)(defl=defl).val()
    else:
        sh = _W["shapes"][part]
    x, y, z, rz = pose
    return sh.moved(cq.Location(cq.Vector(x, y, z), cq.Vector(0, 0, 1), rz))


def _bb(s, m=0.06):
    b = s.BoundingBox()
    return (b.xmin - m, b.xmax + m, b.ymin - m, b.ymax + m, b.zmin - m, b.zmax + m)


def _hit(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3] and a[4] < b[5] and b[4] < a[5]


def check_frame(args):
    i, P, f = args
    V = _W["V"]
    names = list(P)
    S = {n: _placed(n, P[n], f["defl"].get(n)) for n in names}
    B = {n: _bb(S[n]) for n in names}
    hits = []
    todo = f.get("pairs")
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            if todo is not None and (a, b) not in todo:
                continue
            if not _hit(B[a], B[b]):
                continue
            if _W["group"][a] == "fixed" and _W["group"][b] == "fixed" and i > 0:
                continue
            try:
                v = S[a].intersect(S[b]).Volume()
            except Exception:                                          # noqa: BLE001
                v = -1.0
            if v > 1e-3 or v < 0:
                hits.append([a, b, round(v, 4)])
    gaps = []
    gtodo = f.get("gpairs")
    for mv, gd, lim, what in GUIDES:
        for j in range(V.n):
            a, b = mv.format(j=j), gd.format(j=j)
            if gtodo is not None and (a, b) not in gtodo:
                if "{" not in mv and "{" not in gd:
                    break
                continue
            d = S[a].distance(S[b])
            gaps.append([a, b, round(d, 4), lim, what])
            if "{" not in mv and "{" not in gd:
                break
    tend = tendon_check(S, f["out"])
    if abs((f.get("drv", math.pi) % (2 * math.pi)) - math.pi) < 1e-6:     # the driver at rest: its lock crescent holds the star
        gaps.append(["g2", "cup", round(S["g2"].distance(S["cup"]), 4), 0.35, "ゼネバのロック：止まっている間の三日月と十字車（すきま 0.3）"])
    # the nose stays on the tooth while it turns the ring, from where the pins start to drop (before that the tooth's inner
    # corner, cut back to clear the rod at rest, lets the nose run up to 0.24 ahead: the ring only starts a little later)
    if f["th"] >= V.cm["drop_deg"][0]:
        d = S["rod"].distance(S["ring"])
        gaps.append(["rod", "ring", round(d, 4), 0.06, "押し棒の先：リングの歯（ロックピンが下がり始める 3° から）"])
    return i, hits, gaps, tend


TENDON_TOL = 0.02      # the wire may sink this far into a part (mesh and polyline error); a touch is r


def tendon_check(S, out):
    """The tendons as solids-of-centreline: each strand's axis (tendon_line) against every placed part
    (closest distance, must be >= r - TENDON_TOL; the drum's wrap and the pulley are touched at r), the
    crimp sleeve against every part but its own drum, and the strands against each other and themselves
    (>= 2r). Returns {"min": [[strand, part, distance, limit]], "bad": [...]}."""
    V = _W["V"]
    r = V.mo["tendon"]["r"]
    paths = _W.setdefault("paths", tendon_paths(V))
    sl = V.mo["anchor"]["sleeve"]
    lines, names, rows, bad = [], [], [], []
    for j in range(V.n):
        for p, tag in zip(paths, ("b", "t")):
            L = tendon_line(V, j, p, out[j])
            lines.append(L[1:])
            names.append(f"tendon_{j}{tag}")
            wire = cq.Wire.makePolygon([cq.Vector(*map(float, q)) for q in L[1:]])
            lo, hi = L[1:].min(0) - r - 0.1, L[1:].max(0) + r + 0.1
            sleeve = cq.Solid.makeCylinder(sl["r"], float(np.linalg.norm(L[0] - L[1])), cq.Vector(*map(float, L[1])), cq.Vector(0, 0, 1))
            for n, sh in S.items():
                b = _bb(sh, 0)
                if b[1] < lo[0] or b[0] > hi[0] or b[3] < lo[1] or b[2] > hi[1] or b[5] < lo[2] or b[4] > hi[2]:
                    pass
                else:
                    d = sh.distance(wire)
                    rows.append([names[-1], n, round(d, 4), r - TENDON_TOL])
                    if d < r - TENDON_TOL:
                        bad.append(rows[-1])
                if n != f"output_{j}" and _hit(_bb(sh), _bb(sleeve)):
                    d = sh.distance(sleeve)
                    rows.append([names[-1] + "_sleeve", n, round(d, 4), 0.05])
                    if d < 0.05:
                        bad.append(rows[-1])
    for a, b, d in wire_gaps(lines, r):
        rows.append([names[a], names[b], round(d, 4), 2 * r])
        if d < 2 * r - TENDON_TOL:
            bad.append(rows[-1])
    return dict(rows=rows, bad=bad)


def tendon_range_frame(th):
    """All four drums at th (deg), everything else at frame 0: the tendons over the drum's whole range."""
    V = _W["V"]
    P = _W["P0"]
    S = {n: _placed(n, P[n], None) for n in P}
    for j in range(V.n):
        x, y, z, _rz = P[f"output_{j}"]
        S[f"output_{j}"] = _placed(f"output_{j}", [x, y, z, V.angs[j] + th])
    return th, tendon_check(S, [th] * V.n)


def tendon_range(P0, procs=None):
    lo, hi = TENDON_RANGE()
    ths = list(np.arange(lo, hi + 1e-9, 4.0))
    ctx = mp.get_context("spawn")
    with ctx.Pool(procs or max(1, min(16, mp.cpu_count() - 2)), initializer=_init_worker, initargs=(P0,)) as pool:
        return pool.map(tendon_range_frame, ths, chunksize=1)


def TENDON_RANGE():
    """The drum's range: the joints' range (finger.range_deg) / joint_per_drum, over all modules."""
    from orf.params import load_config
    c, V = load_config(), V2()
    k = V.c["demo"]["joint_per_drum"]
    lo = min(r[0] for r in c["finger"]["range_deg"]) / k
    hi = max(r[1] for r in c["finger"]["range_deg"]) / k
    return lo, hi


def tendon_summary(rows_by_frame):
    """Worst row of each kind (strand class x part class) over frames: [{what, a, b, min, limit, ok, frame}]."""
    worst = {}
    for i, rows in rows_by_frame:
        for a, b, d, lim in rows:
            ka = "結び目" if a.endswith("_sleeve") else "腱"
            pb = b.split("_")[0]
            kb = "腱どうし" if pb == "tendon" else pb
            key = (ka, kb)
            if key not in worst or d < worst[key]["min"]:
                worst[key] = dict(a=a, b=b, min=d, limit=lim, ok=d >= lim - 1e-6 if pb != "tendon" else d >= lim - TENDON_TOL, frame=i)
    return [dict(what=f"{k[0]}：{k[1]}", **v) for k, v in sorted(worst.items(), key=lambda kv: kv[1]["min"] - kv[1]["limit"])]


def _guide_pairs(V):
    out = []
    for mv, gd, _lim, _what in GUIDES:
        for j in range(V.n):
            out.append((mv.format(j=j), gd.format(j=j)))
            if "{" not in mv and "{" not in gd:
                break
    return out


def _overlap_pairs(res):
    """Every overlapping pair over all checked frames: its largest volume, the frames it is in."""
    out = {}
    for i, h, _g in res:
        for a, b, v in h:
            k = f"{a} / {b}"
            o = out.setdefault(k, dict(max_mm3=0.0, frames=0, first=i))
            o["max_mm3"], o["frames"] = max(o["max_mm3"], v), o["frames"] + 1
    return out


def run_check(FP, frames, every=3, keep=(), procs=None):
    """Every pair of parts (and every guide) in every checked frame. A pair whose two poses (and leaf deflections)
    are the same as in a frame already checked is not computed again: its result is copied from that frame."""
    idx = sorted(set(range(0, len(FP), every)) | set(keep))
    V = V2()
    names = list(FP[0])
    pairs = [(names[x], names[y]) for x in range(len(names)) for y in range(x + 1, len(names))]
    gpairs = _guide_pairs(V)
    seen, gseen, args, dups, gdups = {}, {}, [], {}, {}
    # results kept from run to run (cad/out/v2/check_cache.jsonl), by the two parts' shapes and poses: after a change
    # only the pairs with a changed part are computed again, and a stopped run goes on where it was
    part_of = {n: p for n, p, *_ in instance_list(V)}
    sha = {p: hashlib.sha1((OUT / f"{p}.brep").read_bytes()).hexdigest()[:12] for p in set(part_of.values())}
    lims = {(mv.format(j=j), gd.format(j=j)): (lim, what) for mv, gd, lim, what in GUIDES for j in range(V.n)}
    cfile, cache, hit0, gap0, ck = OUT / "check_cache.jsonl", {}, {}, {}, {}
    if cfile.exists():
        for ln in cfile.read_text().splitlines():
            try:
                k, v = json.loads(ln)
                cache[k] = v
            except ValueError:                                         # a line cut short when a run was stopped
                pass
    ckey = lambda t, a, b, ka, kb, first=0: hashlib.sha1(repr((t, a, b, sha[part_of[a]], sha[part_of[b]], ka, kb, first)).encode()).hexdigest()[:20]
    n_all = n_new = 0
    for i in idx:
        dfl = deflections(V, frames[i])
        key = {n: (tuple(round(float(v), 6) for v in FP[i][n]), round(float(dfl.get(n) or 0.0), 6)) for n in names}
        todo, gtodo = set(), set()
        for a, b in pairs:
            k = (a, b, key[a], key[b], i == 0)
            n_all += 1
            if k in seen:
                dups.setdefault(i, {})[(a, b)] = seen[k]
            else:
                seen[k] = i
                c = ckey("v", a, b, key[a], key[b], int(i == 0))
                if c in cache:
                    if cache[c] is not None:
                        hit0.setdefault(i, []).append([a, b, cache[c]])
                    continue
                ck[(i, "v", a, b)] = c
                todo.add((a, b))
                n_new += 1
        for a, b in gpairs:
            k = (a, b, key[a], key[b])
            if k in gseen:
                gdups.setdefault(i, {})[(a, b)] = gseen[k]
            else:
                gseen[k] = i
                c = ckey("g", a, b, key[a], key[b])
                if c in cache:
                    gap0.setdefault(i, []).append([a, b, cache[c], *lims[(a, b)]])
                    continue
                ck[(i, "g", a, b)] = c
                gtodo.add((a, b))
        args.append((i, FP[i], {"th": frames[i]["th"], "out": frames[i]["out"], "drv": frames[i]["drv"], "defl": dfl,
                                "pairs": todo, "gpairs": gtodo}))
    print(f"check: {len(idx)} frames, pairs to compute {n_new} of {n_all}", flush=True)
    args.sort(key=lambda t: -len(t[2]["pairs"]))                      # the big frames first
    ctx = mp.get_context("spawn")
    with ctx.Pool(procs or max(1, min(16, mp.cpu_count() - 2)), initializer=_init_worker) as pool:
        res = []
        with cfile.open("a") as fo:
            for i, hs, gs, t in pool.imap_unordered(check_frame, args, chunksize=1):
                vol = {(h[0], h[1]): h[2] for h in hs}
                gd = {(g[0], g[1]): g[2] for g in gs if g[4] == lims.get((g[0], g[1]), (0, None))[1]}
                for kind, got in (("v", vol), ("g", gd)):
                    for a, b in next(q[2]["pairs" if kind == "v" else "gpairs"] for q in args if q[0] == i):
                        if kind == "v" or (a, b) in got:
                            fo.write(json.dumps([ck[(i, kind, a, b)], got.get((a, b))]) + "\n")
                fo.flush()
                res.append((i, hs + hit0.get(i, []), gs + gap0.get(i, []), t))
                if len(res) % 20 == 0:
                    print(f"  {len(res)} / {len(args)} frames", flush=True)
    hitmap = {(i, a, b): h for i, hs, _g, _t in res for h in hs for a, b in [tuple(h[:2])]}
    whats = {w for *_r, w in GUIDES}
    gidx = {}
    for i, _h, gs, _t in res:
        for g in gs:
            if g[4] in whats:
                gidx.setdefault((i, g[0], g[1]), []).append(g)
    out = []
    for i, hs, gs, t in sorted(res, key=lambda r: r[0]):
        hs = list(hs) + [list(hitmap[(i0, a, b)]) for (a, b), i0 in dups.get(i, {}).items() if (i0, a, b) in hitmap]
        gs = list(gs) + [list(g) for (a, b), i0 in gdups.get(i, {}).items() for g in gidx.get((i0, a, b), [])]
        out.append((i, hs, gs, t))
    return out


# ---------------------------------------------------------------------- export
def mesh(w, tol=0.02, ang=0.25):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_web.stl"
    cq.exporters.export(w, str(tmp), tolerance=tol, angularTolerance=ang)
    raw = tmp.read_bytes()
    tmp.unlink()
    n = int.from_bytes(raw[80:84], "little")
    tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return dict(tri=n, pos=base64.b64encode(tri["v"].astype("<f4").tobytes()).decode())


def b64f(a):
    return base64.b64encode(np.asarray(a, "<f4").tobytes()).decode()


NOTES = {
    "ring": "反映リング（共通）。下面にロックピンの足の溝4本、反映の位置ごとに押し棒の先が押す歯（面は押し棒の先の通り道から削り出す）。歯とリングへの壁は1つのなめらかな塊（押し棒の上で歯の輪郭を 45° で絞って、角を丸めた −16〜+16° の扇形の壁へ。根元は内側を −28〜+19° まで広げ、リングとの角に 45° のリブ）。上面は隔壁の下面の近くまで厚い（詰まって傾くとき、隔壁の面とつめで受ける）。戻しの板ばねが押すピン（一体。リングを下にして印刷すると、ピンが先に台に着くので、リングの下にサポートが要る）。縁に、隔壁のつめを通す切り欠き ×4",
    "plate": "面2の隔壁（固定）：リングの軸、リングを受けるつめ（リングの縁の切り欠きを合わせて入れ、44° 回してかける）、腕（幅 7.4、根元は棚の幅 14.4）と外周の輪（r 36.75〜38.35：mid の筒の上の段にはまって中心が決まり、M2 × 6 ×4 で止める。穴 φ2.5）、ケースの耳の台 ×8（耳のボスがはまる穴 φ5.9：ケースの位置を決める）、リングのピンの円弧の穴（θ = 0 の止め。入れるときの 44° まで長い）、戻しの板ばねの根元のあご",
    "lock_pin": "ロックピン ×4。本体 3×3、足 φ3（一体）、先は 1.6×2.8 の板",
    "case": "モジュールのケース ×4：肉厚 1.5、ケースの爪 10枚（一体）、ボタンの穴、ロックピンの案内（一体）。耳 ×2（z 15.6〜17.6、根元 R1.0）。耳の下のボス φ5.6 が隔壁（面2）の台の穴 φ5.9 にはまってケースの位置を決め（入力歯車とリングギアのかみ合い）、棚の上に直に乗る。ドラムの受けの柱と一緒に M2 × 25 で締める（穴 φ2.5）",
    "input": "入力歯車 ×4 と 動力のピニオン ×1（同じ部品）：12歯 m1.0・転位 +0.4・歯幅 9、軸、入力の爪 10枚が一体。下に中間軸 φ5 の穴（ピニオンで使う）。軸の下の軸受はカラー（input_collar）",
    "ring_gear": "動力のリングギア：内歯 64、m1.0・転位 +0.4・歯幅 9（歯はピッチ円で 1.15：例外として認めた。根元へ太くなり約 2.2）",
    "output": "出力軸とドラム（一体）：スリーブが乗る所は円弧三角形の断面（キーなし）。N2 = 1。腱の止めの穴 2本（φ0.9：巻き終わりから内向きに入り、上のつばの上面へ。上面で腱の端を結び目にして止める）",
    "sleeve": "スリーブ ×4：円弧三角形の穴、両端に爪 10枚、シフタの溝",
    "shifter": "シフタ ×4：スリーブの溝に入る半円と、フォークの窓を通る軸",
    "fork": "シフトフォーク ×4：ケースの壁に沿うレール（-y 側、シフタの窓）、ロックの台（溝2つ）、C形の板ばねの先をはさむ柱（上下の山）",
    "slider": "予約スライダ ×4：ケースの壁に沿う厚い板（2.5〜3.3）と丸いピン（一体）。ピンがボタンの溝カムに入り、上のあごで C形の板ばねの根元をはさむ",
    "c_spring": "予約の板ばね ×4（鋼 SUS301-CSP 0.25、C形：半径 6.6、幅 3.5、270°）。根元はスライダ、先はフォーク。スライダが 5 mm 動いてもフォークが止められている間はたわんで待つ",
    "ring_leaf": "反映リングの戻しの板ばね ×1（鋼 SUS301-CSP 0.2×3×18、縦に立てる）。隔壁の上で、リングのピンを押し戻す",
    "pulley": "腱のガイド滑車 ×8（玉軸受 681：1×3×1 をそのまま。軸はピアノ線 φ1。案1より 0.9 mm 外）",
    "button": "ラッチのボタン ×4：角を R1.2 で丸めた棒、溝カムの耳（一体。台まで埋めて、印刷で張り出しなし。根元は z 5.0 まで高い板）。ハートカムは仕様（未作図）",
    "bracket": "ドラムの軸の受け ×4：板（厚さ 3.3、z 31.0〜34.3）が滑車 2個のほお板の上と柱 2本まで1枚でつながり、腱は板の穴を通る。腱の側だけ開いた筒（厚さ 1.5）でケースの上に乗り、柱（φ5.5）とは縦の壁 4.0 でつながる。M2 × 25 が 受け・柱・ケースの耳 を通り、棚の溝のナットで締める。滑車の軸は鋼のピン φ1（穴のまわりは 1.5 mm）",
    "cup": "ターレット（1部品）：カップ・筒・ゼネバの十字車（8溝、中心距離 24、z -34.3〜-30.3、中心軸 φ3 に穴 φ3.3 で乗る）。押し棒の切り欠きは z -5.1 まで（底の角 R0.8）。まわりの帯（z -2.2 より下は r 14.4、上は r 13）が、押し棒の下で切り欠きの外側をつなぐ。反対側に戻しの引きばねをかける舌（カムの上・ロックピンの下、縦の穴 φ1.2）：カップの縁の全厚 1.5 に ±64° の幅で立つ壁の端から端へ渡るブリッジ。壁側の下面は 45° のリブ。両端 R1.0。十字車の角は R0.76 で丸めて 1.5 以上",
    "cam": "カム（ワンウェイB 内蔵、基礎円 5.0）。ワンウェイB は幅 6 でカムより 1 長く、下へ 1 出る",
    "rod": "押し棒（1部品）：断面 6×3.8、先は半径 3 の半円、まわりの角は R1.2。内側の端はカムを上下のあご（厚さ 1.6、すきま 0.2）ではさみ（上下の止め）、引きばねをかける水平の舌（縦の穴 φ1.2）がある。横向きに印刷",
    "rod_spring": "押し棒の戻しの引張りコイルばね（購入品）：SUS304 線径 0.2・外径 3.0、自由長 7.5（フックの内側）、0.06 N/mm、初張力 0.05 N。カムの上で中心をまたぎ、押し棒の舌とカップの舌をつなぐ（z 3.0〜6.0、ロックピンの下）。力 0.18 N（静止）〜0.45 N（突き出し 4.5）",
    "transfer_center": "受け渡しの歯車（中心）：34歯 m1.0・歯幅 7。ギアヘッドの出力軸 φ6 に D 形の穴（両側、すきま 0.05）で付ける。ハブは下へ -100.7 まで（ギアヘッドの隔壁の穴の中）、かかる長さ 9.4・面圧 14.1 MPa",
    "transfer_lay": "受け渡しの歯車（中間軸）：18歯 m1.0・歯幅 7。中間軸の M5 ボルトの頭（二面幅 8）がハブの六角の穴に入って歯車を回す（面圧 6.8 MPa）。ハブはギアヘッドの隔壁の穴の中で回る（中間軸の下の軸受、すきま 0.15）。34/18 で 1.89 倍に増速",
    "layshaft": "中間軸 = 市販の六角ボルト M5 × 75（半ねじ、ねじ部 16）：頭を下にして受け渡しの歯車の六角の穴へ、上の端（ねじ部）はピニオンの中で両側 D に削る（片側 1.0）。225°・r 26。軸受は書き込みモーターの隔壁の穴（ねじのない軸部）",
    "power_motor": "動力モーター（購入品）：マブチ RS-540SH（φ35.8 × 50、軸 φ3.17）。形はデータシートの外形を簡単にしたもの",
    "gearhead": "遊星ギアヘッド（購入品）：540 用 φ36 × 30、約 1:100。出力の面をギアヘッドの隔壁に M3 ×4 で止める。出力軸 φ6 × 12、M3 の穴（PCD 28）、出力の面の段 φ12 × 2 は型番が決まるまでの仮の値",
    "gearhead_shaft": "ギアヘッドの出力軸（ギアヘッドの一部。型番が決まるまで仮の φ6 × 12）：両側 D カット（片側 1.1、厚さ 3.8）。片側 D の型番なら反対側をやすりで削る",
    "writer_motor": "書き込みモーター（購入品）：Pololu 100:1 HP 6V、12 CPR エンコーダ付き（12×10 × 24 ＋ エンコーダ 8、軸 φ3 D形）。ギアボックスの面を M1.6 ×2 で隔壁の下につるす。軸はカップリングで中心軸へ",
    "writer_plate": "書き込みモーターの隔壁（z -57〜-54、外周 r 38.35：mid と writer の筒の段にはまって中心が決まり、M2 × 12 ×4 で締める。穴 φ2.5）：モーターを M1.6 × 3 ×2 でつるす（頭は座ぐりの中）、中間軸の軸受の穴、G2 のピンを立てる柱（45°、r 24、φ6.2、D 形の穴）が一体",
    "screw": "なべ小ねじ M1.6 × 3（購入品）×2：書き込みモーターを隔壁に止める。ギアボックスの面のねじ穴に 1.2 入る（Pololu の上限 1.3）",
    "coupling": "固定カップリング φ3–φ3（購入品）：外径 7、長さ 10、止めねじ M2 ×2。モーターの軸（D形）5.8、中心軸 4.0 が入る",
    "writer_shaft": "書き込み係の中心軸（焼入れ軸 φ3 × 50.3）：カップリングから G1（ワンウェイA）・十字車の穴を通り、カム（ワンウェイB）まで。上の端はカムの上面",
    "g1": "G1（36歯、m1.0）：ハブにワンウェイA（下から）。ハブの上の端は十字車の下 0.3 まで伸び、ターレットを下から支える。正転で中心軸に回され、逆転では空回り",
    "g2": "G2（12歯、入力歯車と同じ大きさ。転位なし）＋ゼネバの駆動車（腕、ロックの三日月 r 5.5、ピン φ3）：1部品。鋼のピンにワンウェイC で乗る（逆に回らない＝逆転止め）。G1:G2 = 3：モーター 1/3 回転で1駅",
    "g2_pin": "G2 の軸（鋼の平行ピン φ3 × 16、購入品）：根元を片側 0.3 平らに削る（Dカット、長さ 10.4）。柱の D 形の穴にすきまばめ＝回らない。下は穴の底、上は G2 の腕がふさいで抜けない（圧入しない）",
    "oneway": "ワンウェイクラッチ INA HF0306（3 × 6.5 × 6、購入品）×3：A は G1、B はカム、C は G2",
    "input_collar": "入力歯車のカラー ×4：ケースの下の端とリングギアの間（2.0）をうめる C 形。入力歯車の軸へ横からはめて、一緒にケースへ入れる。リングギアと入力歯車が軸方向に動くのを止め、上の筒が入力歯車の軸の下の軸受になる。外筒に当たる張り出し ×2 で回らない（切り口は外向き）",
    "lay_collar": "中間軸のカラー ×1：受け渡しの歯車と書き込みモーターの隔壁の間（34）をうめるつば付きの筒。つばが中心の歯車の歯の上にもかかり、2つの歯車と中間軸のボルトが上へ抜けない。つばを下にして印刷",
    "pinion_collar": "ピニオンのカラー ×1：ピニオンの軸へ横からはめる C 形。左右の腕が両隣のケースの下の端の下に入り、ピニオンが中間軸から上へ抜けるのを止める。軸の上の軸受にもなる",
    "housing_mid": "外筒（中）：r 37〜40、z -54〜14.1（両端の外側の縁 r 38.5〜40 は隔壁の厚さだけ伸びる：位置決めの段）。上の端の棚 ×4（45° おき、穴は周の向きに 1.5 長い長穴、ナットは溝の中でずれる）と下の端の台 ×4 に M2 のナットを横から入れる溝。内側にリングギアを下から受ける段（r 34.5〜37、z -30.2、下は 45° の斜面）。台の根元 R1.0、台の下は 45° の斜面（印刷でサポートなし）",
    "housing_writer": "外筒（書き込みモーター）：r 37〜40、z -99〜-57（両端に位置決めの段）。上の端はねじの頭の台、下の端の台に M2 のナットの溝",
    "housing_motor": "外筒（動力モーター）：r 37〜40、z -187〜-103（上の端に位置決めの段）。上の端にねじの頭の台。下の端（肘の側）は開いている",
    "gear_plate": "ギアヘッドの隔壁（z -103〜-99、外周 r 38.35：writer と motor の筒の段にはまる）：ギアヘッドの出力の面の段 φ12 を下の穴 φ12.2 × 2 にはめて中心を決め、M3 低頭ねじ ×4 で止める（穴 φ3.5、頭は座ぐりの中、下に 1.8）、出力軸の穴 φ8、中間軸の下の端の止まり穴（底 2.45）。writer と motor の筒ではさみ M2 × 12 ×4 で締める",
    "bolt_m2x6": "なべ小ねじ M2 × 6（購入品）×4：面2の隔壁を mid の筒に止める（ナットは筒の台の溝）",
    "bolt_m2x12": "六角穴付きボルト M2 × 12（購入品）×8：書き込みモーターの隔壁とギアヘッドの隔壁を、上下の筒ではさんで止める（頭は下の筒の台の下、ナットは上の筒の台の溝）。台の下の斜面に頭の逃げ φ4.3 を抜き、六角レンチ 1.5 を下から入れる（書き込みモーターの隔壁は下の台の穴 φ2.5 を通す）",
    "bolt_m2x25": "極低頭ねじ M2 × 25（頭 φ4 × 0.8、購入品）×8：ドラムの受け・柱・ケースの耳（とボス）を1本で締める（ナットは棚の長穴の上の溝）。頭の上は 35.12（指の手首の板 35.3 の下）",
    "nut_m2": "六角ナット M2（二面幅 4、厚さ 1.6、購入品）×20",
    "screw_m3": "低頭ねじ M3 × 5（購入品）×4：ギアヘッドの出力の面を隔壁に止める（ギアヘッドのねじ穴に 3.2 入る。型番が決まったら長さを確かめる）",
}


def _inst_part(inst, name):
    return next(p for n, p, *_r in inst if n == name)


def finger_frames(V, fr):
    """The finger (cad/build_finger.py parts, MuJoCo kinematics of orf/finger_mech.py) for each frame:
    body poses and the strands from the wrist eyelet on, in the finger's frame (mm). The finger's frame
    sits on the forearm: finger (x, y, z) -> forearm (y, z, x - x_wrist + end_z)."""
    import mujoco

    from orf.finger_paths import body_poses, finger_model, polyline, set_q
    from orf.params import load_config
    c = load_config()
    M, D = finger_model(c)
    names = ["ABD", "MCP", "PIP", "DIP"]
    bodies = ["yoke", "prox", "mid", "dist"]
    rng = c["finger"]["range_deg"]
    pose, strands, counts = [], [], []
    for f in fr:
        q = {n: min(max(v, lo), hi) for n, v, (lo, hi) in zip(names, f["q"], rng)}
        set_q(M, D, q)
        bp = body_poses(M, D, bodies)
        for b in bodies:
            x, Rm = bp[b]
            qu = np.zeros(4)
            mujoco.mju_mat2Quat(qu, np.ascontiguousarray(Rm).ravel())
            pose.extend([*x, *qu])
        for i in range(M.ntendon):
            p = polyline(M, D, i, step_deg=4.0) * 1e3
            p = p[1:]                                                 # from the wrist eyelet on
            counts.append(len(p))
            strands.extend(p.ravel())
    fa = json.loads((ROOT / "viz" / "web" / "finger" / "anim.json").read_text())
    x_wrist = c["sim"]["x_wrist"] * 1e3
    return dict(dz=V.mo["tendon"]["end_z"] - x_wrist, bodies=bodies, pose=b64f(pose), counts=counts, strands=b64f(strands),
                n_tendons=int(M.ntendon), strand_r=c["finger"]["mech"]["strand_r"],
                parts=[dict(name=p["name"], body=p["body"], rgba=p["rgba"], file=f"finger/{p['name']}.json") for p in fa["parts"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    V = V2()
    W = load_or_build(V)                                              # cad.prebuild makes them in parallel
    if not _brep_cache_ok():
        save_breps(W)
    print(f"built {len(W)} parts {time.time() - t0:6.1f} s", flush=True)
    for d in (OUT, WEB, RES):
        d.mkdir(parents=True, exist_ok=True)
    PP = Parts(V)
    for k, w in W.items():
        cq.exporters.export(w, str(OUT / f"{k}.step"))
        cq.exporters.export(w, str(OUT / f"{k}.stl"), tolerance=0.02, angularTolerance=0.2)
        if k in STEEL_SHEET + ("rod_spring",):                  # a mesh that bends (or stretches): each vertex carries its weight
            tri, wt = getattr(PP, k + "_mesh")()
            js = dict(tri=len(tri), pos=b64f(tri.ravel()), w=b64f(wt.ravel()))
        else:
            js = mesh(w, 0.06 if k.startswith("housing") else 0.03 if k in ("case", "plate", "ring_gear", "power_motor", "gearhead", "transfer_center", "gear_plate") else 0.02)
        (WEB / f"{k}.json").write_text(json.dumps(js))
    fr = Timeline(V).run()
    FP = [poses(V, f) for f in fr]
    inst = instance_list(V)
    check = None
    if not a.no_check:
        keyf = [i for i in range(1, len(fr)) if (fr[i]["th"] > 0) != (fr[i - 1]["th"] > 0) or fr[i]["fork"] != fr[i - 1]["fork"] and i % 2 == 0
                or max(fr[i]["b"]) >= V.lat["bottom"] - 0.6 and i % 2 == 0]
        res = run_check(FP, fr, every=9 if a.quick else 3, keep=keyf)
        tres = [(i, t["rows"]) for i, _h, _g, t in res]
        tbad = [(i, t["bad"]) for i, _h, _g, t in res if t["bad"]]
        res = [(i, h, g) for i, h, g, _t in res]
        rng = tendon_range(FP[0])
        lo, hi = TENDON_RANGE()
        tend = dict(frames=tendon_summary(tres), frames_bad=len(tbad), bad_examples=tbad[:5],
                    range=dict(deg=[round(lo, 1), round(hi, 1)], step=4.0, rows=tendon_summary([(f"{th:.0f}°", t["rows"]) for th, t in rng]),
                               n_bad=sum(1 for _th, t in rng if t["bad"])),
                    r=V.mo["tendon"]["r"], tol=TENDON_TOL, wrap_deg=V.mo["tendon"]["wrap_deg"])
        print(f"tendons: frames with problems {len(tbad)}, range {lo:.0f}..{hi:.0f} deg problems {tend['range']['n_bad']}")
        for r_ in tend["frames"][:6] + tend["range"]["rows"][:6]:
            print("  ", r_)
        n_hit = sum(1 for _, h, _ in res if h)
        worst = {}
        for i, h, g in res:
            for mv, gd, d, lim, what in g:
                key = what
                if key not in worst or d > worst[key][0]:
                    worst[key] = [d, lim, i, mv, gd]
        gaps = [dict(what=k, max_gap=v[0], limit=v[1], ok=v[0] <= v[1] + 1e-6, frame=v[2]) for k, v in worst.items()]
        check = dict(frames_checked=len(res), frames_total=len(fr), frames_with_overlap=n_hit,
                     overlaps=[dict(frame=i, t=round(fr[i]["t"], 2), pairs=h) for i, h, _ in res if h][:40],
                     overlap_pairs=_overlap_pairs(res),
                     guides=gaps, ok=bool(n_hit == 0 and all(g["ok"] for g in gaps)), checked=[i for i, _, _ in res],
                     per_frame={i: dict(hits=h, gaps=[x[:3] for x in g if x[2] > x[3] + 1e-6]) for i, h, g in res},
                     tendons=tend)
        check["ok"] = bool(check["ok"] and not tbad and tend["range"]["n_bad"] == 0)
        print(f"check: {len(res)} frames, overlaps in {n_hit}, guides ok: {all(g['ok'] for g in gaps)}  {time.time() - t0:.0f} s")
        for k_, o_ in sorted(check["overlap_pairs"].items(), key=lambda kv: -kv[1]["max_mm3"]):
            print(f"  overlap pair {k_}: max {o_['max_mm3']} mm3 in {o_['frames']} frames (first {o_['first']})")
        for g in gaps:
            print(f"  {g['what']:30s} max gap {g['max_gap']:.3f} (<= {g['limit']}) {'OK' if g['ok'] else 'NG'}")
        for o in check["overlaps"][:8]:
            print("  overlap", o)
    movers = [n for n, *_r, g in inst if g == "move"]
    arr = np.array([[FP[i][n] for n in movers] for i in range(len(fr))], float)
    dnames = [n for n, p, *_r in inst if p in DEFORM]
    dval = np.array([[deflections(V, f)[n] for n in dnames] for f in fr], float)
    state = [dict(t=round(f["t"], 3), text=f["text"], staged=f["staged"], active=f["active"], th=round(f["th"], 3),
                  drop=round(f["drop"], 3), eng=round(f["eng"], 3), tip=round(f["tip"], 3), power=f["power"],
                  A=round(f["A"], 2), fork=[round(x, 3) for x in f["fork"]], b=[round(x, 3) for x in f["b"]],
                  slider=[round(x, 3) for x in f["slider"]], q=[round(x, 2) for x in f["q"]],
                  c_defl=[round(x, 3) for x in f["c_defl"]], leaf=round(f["leaf"], 3)) for f in fr]
    pf = {}
    if check:
        for i, v in check.pop("per_frame").items():
            if v["hits"] or v["gaps"]:
                pf[str(i)] = v
    td = V.mo["tendon"]
    tendons = dict(paths=tendon_paths(V), r=td["r"], bead_pitch=td["bead_pitch"], r_drum=V.mo["drum"]["r"],
                   angs=list(V.angs), Rm=V.Rm, sleeve=V.mo["anchor"]["sleeve"])
    anim = dict(fps=V.c["demo"]["fps"], n=len(fr), movers=movers, pose=b64f(arr.ravel()),
                deform=dict(names=dnames, dir={n: DEFORM[_inst_part(inst, n)] for n in dnames}, val=b64f(dval.ravel())),
                fixed={n: FP[0][n] for n, *_r, g in inst if g == "fixed"}, state=state,
                check_frames=check["checked"] if check else [], problems=pf, tendons=tendons,
                finger=finger_frames(V, fr))
    if check:
        check.pop("checked")
    (WEB / "anim.json").write_text(json.dumps(anim, ensure_ascii=False, separators=(",", ":")))
    dc = V.design_checks()
    man = dict(parts=[dict(name=k, file=f"v2/{k}.json", note=NOTES.get(k, ""),
                           size_mm=[round(x, 1) for x in (lambda b: (b.xlen, b.ylen, b.zlen))(W[k].val().BoundingBox())],
                           count=sum(1 for _n, p, *_ in inst if p == k)) for k in W],
               instances=[dict(name=n, part=p, rgba=col + [al], group=g) for n, p, col, al, g in inst],
               design=dc, check=check,
               bought=__import__("yaml").safe_load((ROOT / "config" / "v2_bought.yaml").read_text())["groups"],
               finger_notes=__import__("cad.build_finger", fromlist=["NOTES"]).NOTES)
    (WEB / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (RES / "check.json").write_text(json.dumps(dict(design=dc, check=check), ensure_ascii=False, indent=1))
    print("design ok:", dc["ok"], f"-> {WEB}  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
