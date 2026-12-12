"""Parts of the preselect / commit mechanism, their motion, and the check that they
neither collide nor float (checkpoint 2 study).

    python -m cad.build_preselect            # parts + animation + full check (a few minutes)
    python -m cad.build_preselect --quick    # check every 6th frame only

Outputs
    cad/out/preselect/*.step, *.stl          printable parts (gitignored)
    viz/web/parts/*.json, manifest.json      meshes for viz/web/parts.html
    viz/web/parts/anim.json                  every part's pose in every frame, state, check per frame
    results/checkpoint2/preselect_mech.json  design numbers, force estimate, check summary

Shapes come from orf/preselect_mech.py (the window and groove paths) and the values in
config/writer.yaml (preselect). The motion is the Timeline of the same module, driven
by the writer motor alone. The check builds the solids at each frame's pose and asks
OpenCascade for (a) the volume shared by every pair of parts (must be 0) and (b) the
distance from each moving part to what guides it (must be within its clearance).

Frames: see orf/preselect_mech.py. Each mesh is written in its own local frame; a pose
(x, y, z, rz) places it: world = translate(x, y, z) . rotate_z(rz) . local.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import multiprocessing as mp
import pathlib
import time

import cadquery as cq
import numpy as np

from orf import involute, shapes
from orf.params import load_config
from orf.preselect_mech import DEMO, JOINED, Mech, Timeline, instance_list, poses, rot, springs, tendon_spec

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "cad" / "out" / "preselect"
WEB = ROOT / "viz" / "web" / "parts"
RES = ROOT / "results" / "checkpoint2"

PINK, BLUE, GREY, ORANGE = [0.85, 0.2, 0.75], [0.15, 0.35, 0.9], [0.6, 0.62, 0.66], [0.95, 0.55, 0.15]
YELLOW, DARK, STEEL, FRAME = [0.95, 0.75, 0.1], [0.35, 0.36, 0.4], [0.75, 0.75, 0.78], [0.55, 0.58, 0.62]


# ---------------------------------------------------------------------- 2D helpers
def poly(pts, z0=0.0, z1=1.0):
    pts = [tuple(map(float, p)) for p in pts]
    return cq.Workplane("XY").polyline(pts).close().extrude(z1 - z0).translate((0, 0, z0))


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0).translate(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))


def rbox(x0, x1, y0, y1, z0, z1, r, ends=0.0):
    """Box along x with its four long edges rounded (radius r) and, if ends > 0, the edges of
    its +x end face rounded too (a rod, not a stick with sharp edges)."""
    w = box(x0, x1, y0, y1, z0, z1).edges("|X").fillet(r)
    if ends > 0:
        w = w.faces(">X").edges().fillet(ends)
    return w


def tube(r0, r1, z0, z1):
    w = cq.Workplane("XY").circle(r1)
    if r0 > 0:
        w = w.circle(r0)
    return w.extrude(z1 - z0).translate((0, 0, z0))


def sector(r0, r1, a0, a1, z0, z1, n=48):
    t = np.radians(np.linspace(a0, a1, n))
    pts = np.vstack([np.stack([r1 * np.cos(t), r1 * np.sin(t)], 1),
                     np.stack([r0 * np.cos(t[::-1]), r0 * np.sin(t[::-1])], 1)])
    return poly(pts, z0, z1)


def cyl(x, y, r, z0, z1):
    return cq.Workplane("XY").center(x, y).circle(r).extrude(z1 - z0).translate((0, 0, z0))


def stadia(path, r, z0, z1):
    """Union of the swept disc of radius r along a polyline (exact envelope of the disc)."""
    w = None
    for p, q in zip(path[:-1], path[1:]):
        L = float(np.hypot(*(q - p)))
        a = math.degrees(math.atan2(q[1] - p[1], q[0] - p[0]))
        m = (p + q) / 2
        s = (cq.Workplane("XY").slot2D(L + 2 * r, 2 * r, a).extrude(z1 - z0)
             .translate((float(m[0]), float(m[1]), z0))) if L > 1e-6 else cyl(p[0], p[1], r, z0, z1)
        w = s if w is None else w.union(s)
    return w


def rotz(w, deg):
    return w.rotate((0, 0, 0), (0, 0, 1), deg)


# ---------------------------------------------------------------------- parts
class Parts:
    def __init__(self, M: Mech):
        self.M = M
        self.ps = M.ps
        self.mp = M.mp

    # ---- commit ring
    def ring(self):
        M, rg = self.M, self.M.rg
        z0, z1 = rg["z"]
        w = tube(rg["r_inner"], rg["r_outer"], z0, z1)
        lo = rg["lobe"]
        tb = rg["tab"]
        for s in M.st_angs:
            w = w.union(sector(rg["r_outer"] - 0.6, lo["r_outer"], s + lo["deg"][0], s + lo["deg"][1], z0, z1))
        ha = math.degrees(tb["width"] / 2 / tb["r"][0])
        w = w.union(sector(tb["r"][0], tb["r"][1], tb["deg"] - ha, tb["deg"] + ha, tb["z"][0], tb["z"][1], 8))
        for s in M.st_angs:
            w = w.cut(rotz(self.window(), s))
        gw = rg["groove"]["width"] / 2
        gp, _ = M.groove_path()
        gp = gp[::4] if len(gp) > 60 else gp
        for a in M.angs:
            path = gp @ rot(a).T
            w = w.cut(stadia(path, gw, z1 - rg["groove"]["depth"], z1 + 0.1))
        return w

    def window(self):
        """Cut for one plunger's pin (station at angle 0), through the ring."""
        M, rg = self.M, self.M.rg
        z0, z1 = rg["z"][0] - 0.1, rg["z"][1] + 0.1
        path, ds = M.window_path(m=29)
        r_w = M.pin_r + rg["window_gap"]
        w = stadia(path, r_w, z0, z1)                                   # the pushing wall
        p0 = M.pin_world_station(0.0)
        rho0, a0 = float(np.hypot(*p0)), math.degrees(math.atan2(p0[1], p0[0]))
        th_max = M.theta(M.d_max) + 0.5
        # the other plungers' pins (at rest) as the ring turns: an arc at rho0
        fr = M.pin_r + rg["window_free"]
        w = w.union(sector(rho0 - fr + 0.05, rho0 + M.pin_r + 0.1, a0 - th_max, a0, z0, z1, 24))
        q = np.radians(a0 - th_max)
        w = w.union(cyl(rho0 * math.cos(q), rho0 * math.sin(q), fr, z0, z1))
        # everything between the path and the bore (the free side)
        r_in = rg["r_inner"] - 0.3
        a_end = math.degrees(math.atan2(path[-1][1], path[-1][0]))
        t = np.radians(np.linspace(a_end - 2.0, a0, 16))
        inner = np.stack([r_in * np.cos(t), r_in * np.sin(t)], 1)
        free = np.vstack([path, [[r_in * math.cos(math.radians(a_end - 2.0)), r_in * math.sin(math.radians(a_end - 2.0))]],
                          inner[1:-1], [[r_in * math.cos(math.radians(a0)), r_in * math.sin(math.radians(a0))]]])
        return w.union(poly(free, z0, z1))

    # ---- plunger (station frame, along +x) and its pin
    def plunger(self):
        pp = self.M.pp
        h = pp["width"] / 2
        w = rbox(pp["rest"], pp["head"]["u"][1], -h, h, -h, h, 0.6)
        hw = pp["head"]["width"] / 2
        w = w.union(box(*pp["head"]["u"], -hw, hw, -h, h))
        cw = pp["collar"]["width"] / 2
        w = w.union(box(*pp["collar"]["u"], -cw, cw, -h, h))
        lu, lv = pp["lug"]["u"], pp["lug"]["v"]
        w = w.union(box(lu[0], lu[1], lv[0], lv[1], -h, h)).union(box(pp["rest"], lu[1], h - 0.1, lv[0] + 0.01, -h, h))
        pn = pp["pin"]
        return w.cut(cyl(pn["u"], pn["v"], pn["diameter"] / 2, -h - 0.1, h + 0.1))

    def plunger_pin(self):
        pn = self.M.pp["pin"]
        return cyl(pn["u"], pn["v"], pn["diameter"] / 2, *pn["z"])

    # ---- lock pin (world frame of module 0, along +x), locked position
    def lock_pin(self):
        M, lp = self.M, self.M.lp
        a = lp["size"] / 2
        z0, z1 = lp["z"]
        zc = (z0 + z1) / 2
        de = math.radians(M.notch["draft_deg"])
        tip = M.pin_tip
        face = M.face_r
        nh = a - (tip - face) * math.tan(de)                            # half height at the tip (wedge, like the notch)
        body = box(M.pin_in, face, -a, a, z0, z1)
        wedge = (cq.Workplane("XZ").polyline([(face, zc - a), (tip, zc - nh), (tip, zc + nh), (face, zc + a)]).close()
                 .extrude(a).translate((0, a, 0)))
        wedge = wedge.union(wedge.mirror("XZ"))
        peg = cyl(M.R_lock, 0, lp["peg"]["diameter"] / 2, *lp["peg"]["z"])
        return body.union(wedge).union(peg)

    # ---- button (world frame of module 0, along +x), OFF position
    def button(self):
        """World frame of module 0 (x = radius), OFF position. A lug on its +y side carries the
        cam slot for the preselect slider's pin: the slot follows the pin's path exactly
        (slider = -ratio * button travel up to ON, then flat, so pushing to the bottom does not
        move the slider further)."""
        M, b = self.M, self.mp["button"]
        w = rbox(M.b_off, M.b_off + b["length"], -b["width"] / 2, b["width"] / 2, -b["height"] / 2, b["height"] / 2,
                 b["edge_r"], b["end_r"])
        lg = b["lug"]
        R = M.Rm
        w = w.union(box(R + lg["x"][0], R + lg["x"][1], b["width"] / 2 - 0.01, lg["y"][1], *lg["z"]))
        sp = self.mp["slider"]["pin"]
        x_pin = R + sum(self.mp["slider"]["arm"]["x"]) / 2
        db = np.linspace(-0.15, M.b_bot - M.b_off + 0.15, 40)
        path = np.array([[x_pin - u, sp["z"] + M.slider_off(M.b_off + u)] for u in db])
        r = sp["diameter"] / 2 + lg["slot_clearance"]
        slot = None
        for p0, p1 in zip(path[:-1], path[1:]):                       # swept disc in the x-z plane, cut along y
            L_ = float(np.hypot(*(p1 - p0)))
            ang = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
            m = (p0 + p1) / 2
            seg = (cq.Workplane("XZ").slot2D(L_ + 2 * r, 2 * r, ang).extrude(-(lg["y"][1] - lg["y"][0] + 0.2))
                   .translate((float(m[0]), lg["y"][0] - 0.1, float(m[1]))))
            slot = seg if slot is None else slot.union(seg)
        return w.cut(slot)

    # ---- module frame parts
    def case(self):
        mp_, M = self.mp, self.M
        c = mp_["case"]
        w = tube(*c["r"], *c["z"])
        cd = mp_["case_disc"]
        disc = tube(cd["r"][0], cd["r"][1], *cd["z"])
        fr = mp_["fork_rail"]
        disc = disc.cut(sector(fr["r"][0] - 0.1, cd["r"][1] + 0.1, fr["deg"][0] - 2, fr["deg"][1] + 2, cd["z"][0] - 0.1, cd["z"][1] + 0.1))
        w = w.union(disc).union(self.dog_pins(cd["z"][0] - M.c["module"]["dog_clutch"]["engage_depth"], cd["z"][0]))
        b = mp_["button"]
        w = w.cut(box(-c["r"][1] - 0.5, -c["r"][0] + 0.5, -b["width"] / 2 - 0.1, b["width"] / 2 + 0.1, -b["height"] / 2 - 0.1, b["height"] / 2 + 0.1))
        lg = b["lug"]
        w = w.cut(box(-c["r"][1] - 0.5, -c["r"][0] + 0.5, b["width"] / 2 - 0.2, lg["y"][1] + 0.1, lg["z"][0] - 0.1, lg["z"][1] + 0.1))
        lp = M.lp
        w = w.cut(box(-c["r"][1] - 0.5, -c["r"][0] + 0.5, -lp["size"] / 2 - 0.05, lp["size"] / 2 + 0.05, lp["z"][0] - 0.05, lp["z"][1] + 0.05))
        return w

    def dog_pins(self, z0, z1, r_extra=0.0):
        d = self.M.c["module"]["dog_clutch"]
        n, rm = d["teeth"], d["mean_radius"]
        w = None
        for k in range(n):
            a = 2 * math.pi * k / n
            p = cyl(rm * math.cos(a), rm * math.sin(a), d["pin_diameter"] / 2 + r_extra, z0, z1)
            w = p if w is None else w.union(p)
        return w

    # ---- power path in front of the clutch, and the output behind it (module.cad_train)
    def _gear(self, z, m, z0, z1, phase=0.0, nf=8):
        b = self.M.ct["backlash"]
        return poly(involute.external(z, m, self.M.alpha, b, phase, n_flank=nf), z0, z1)

    def input_gear(self):
        """Input gear (18 teeth) and the input shaft up into the input dog disc's bore."""
        ig, M = self.M.ct["input_gear"], self.M
        return self._gear(M.z_in, M.m_ring, *ig["z"]).union(tube(0, ig["shaft_r"], *ig["shaft_z"]))

    def pinion(self):
        pn, M = self.M.ct["pinion"], self.M
        return self._gear(M.z_in, M.m_ring, *pn["z"]).union(tube(0, pn["shaft_r"], *pn["shaft_z"]))

    def ring_gear(self):
        """The power ring gear: internal teeth, turned by the pinion, turns every input gear."""
        rg, M = self.M.ct["ring_gear"], self.M
        hole = involute.internal_hole(M.z_ring, M.m_ring, M.alpha, M.ct["backlash"], 0.0, n_flank=6, n_arc=3)
        return tube(0, rg["r_outer"], *rg["z"]).cut(poly(hole, rg["z"][0] - 0.1, rg["z"][1] + 0.1))

    def out_shaft(self):
        """Output shaft: the spline keys the sleeve slides on, and the sun gear at its end."""
        os_, pg, M = self.M.ct["out_shaft"], self.M.pg, self.M
        w = tube(0, os_["r"], *os_["z"])
        k = os_["keys"]
        for i in range(k["n"]):
            w = w.union(rotz(box(os_["r"] - 0.3, k["r_outer"], -k["width"] / 2, k["width"] / 2, *k["z"]), 360 * i / k["n"]))
        sun = self._gear(pg["z_sun"], pg["m"], os_["z"][1] - 0.01, pg["face"][1] + 0.2)
        return w.union(sun)

    def planet(self):
        pg = self.M.pg
        g = self._gear(pg["z_planet"], pg["m"], *pg["face"])
        return g.cut(tube(0, pg["pin_d"] / 2 + pg["bore_clearance"], pg["face"][0] - 0.1, pg["face"][1] + 0.1))

    def pg_housing(self):
        """Fixed internal gear of the planetary, on top of the module case."""
        pg, M = self.M.pg, self.M
        h = pg["housing"]
        hole = involute.internal_hole(pg["z_ring"], pg["m"], M.alpha, M.ct["backlash"], 0.0)
        w = tube(0, h["r_outer"], h["flange_z"][1], h["z"][1]).cut(poly(hole, h["flange_z"][1] - 0.1, h["z"][1] + 0.1))
        return w.union(tube(h["flange_r_inner"], h["r_outer"], *h["flange_z"]))

    def drum(self):
        """Planet carrier (with the planet pins) and the drum, one part; its axle runs in the bracket."""
        ct, M = self.M.ct, self.M
        ca, dr, pg = ct["carrier"], ct["drum"], M.pg
        w = tube(0, ca["r"], *ca["z"])
        for k in range(pg["n"]):
            a = 2 * math.pi * k / pg["n"]
            w = w.union(cyl(M.a_pl * math.cos(a), M.a_pl * math.sin(a), pg["pin_d"] / 2, ca["pin_z"][0], ca["z"][0] + 0.01))
        core = M.r_drum - ct["tendon"]["r"]
        z0, z1 = dr["z"]
        w = w.union(tube(0, core, ca["z"][1] - 0.01, z1))
        w = w.union(tube(0, dr["flange_r"], z0, z0 + dr["flange_t"])).union(tube(0, dr["flange_r"], z1 - dr["flange_t"], z1))
        return w.union(tube(0, dr["axle_r"], z1 - 0.01, dr["axle_z"][1]))

    def bracket(self):
        """Wrist-side bearing plate for the drum axle, with the guide pulleys' cheeks and axles
        and the holes the strands go through."""
        ct, M = self.M.ct, self.M
        bk, pu, dr = ct["bracket"], ct["pulley"], ct["drum"]
        pz = bk["plate_z"]
        w = tube(dr["axle_r"] + bk["axle_clearance"], bk["plate_r"], *pz)
        for sgn in (1, -1):
            w = w.cut(cyl(sgn * pu["x"], pu["y"] + pu["r"], bk["hole_r"], pz[0] - 0.1, pz[1] + 0.1))
        z_bot = M.pg["housing"]["z"][1]
        for sgn, zs in ((1, dr["strand_z"][0]), (-1, dr["strand_z"][1])):
            x0, x1 = sorted((sgn * bk["cheek_x"][0], sgn * bk["cheek_x"][1]))
            w = w.union(box(x0, x1, bk["cheek_y"][0], bk["cheek_y"][1], z_bot, pz[0] + 0.01))
            zc = zs + pu["r"]
            xa0, xa1 = sorted((sgn * (pu["x"] - pu["width"] / 2 - 0.6), sgn * bk["cheek_x"][0] + sgn * 0.01))
            w = w.union(cq.Workplane("YZ").center(pu["y"], zc).circle(pu["axle_r"]).extrude(xa1 - xa0).translate((xa0, 0, 0)))
        return w

    def pulleys(self):
        """The two guide pulleys (axes along the module frame's x), each turns one strand from
        the drum's plane to the wrist."""
        ct = self.M.ct
        pu, dr = ct["pulley"], ct["drum"]
        w = None
        for sgn, zs in ((1, dr["strand_z"][0]), (-1, dr["strand_z"][1])):
            zc = zs + pu["r"]
            g = (cq.Workplane("YZ").center(pu["y"], zc).circle(pu["r"] + ct["tendon"]["r"] + 0.35).circle(pu["bore_r"])
                 .extrude(pu["width"]).translate((sgn * pu["x"] - pu["width"] / 2, 0, 0)))
            gr = (cq.Workplane("YZ").center(pu["y"], zc).circle(pu["r"] + ct["tendon"]["r"] + 0.4).circle(pu["r"] - ct["tendon"]["r"])
                  .extrude(0.6).translate((sgn * pu["x"] - 0.3, 0, 0)))
            g = g.cut(gr)                                                  # the groove the strand runs in
            w = g if w is None else w.union(g)
        return w

    def input_disc(self):
        d = self.mp["input_disc"]
        h = self.M.c["module"]["dog_clutch"]["engage_depth"]
        return tube(d["r"][0], d["r"][1], *d["z"]).union(self.dog_pins(d["z"][1], d["z"][1] + h))

    def sleeve_z(self):
        zi, zc = self.mp["input_disc"]["z"][1], self.mp["case_disc"]["z"][0]
        return zc - (zc - zi - self.M.s_travel), zc                     # OFF position: on the case dogs

    def sleeve(self):
        s = self.mp["sleeve"]
        z0, z1 = self.sleeve_z()
        w = tube(s["bore"], s["r"], z0, z1)
        h = self.M.c["module"]["dog_clutch"]["engage_depth"] + 0.1
        w = w.cut(self.dog_pins(z0 - 0.1, z0 + h, 0.05)).cut(self.dog_pins(z1 - h, z1 + 0.1, 0.05))
        d = self.M.c["module"]["dog_clutch"]                            # open the pin holes to the outside: a slot with
        hw = d["pin_diameter"] / 2 + 0.05                               # parallel walls, not a knife edge where a hole
        for k in range(d["teeth"]):                                     # just breaks through the outer surface
            for za, zb in ((z0 - 0.1, z0 + h), (z1 - h, z1 + 0.1)):
                w = w.cut(rotz(box(d["mean_radius"], s["r"] + 0.5, -hw, hw, za, zb), 360 * k / d["teeth"]))
        g = s["groove"]
        zm = (z0 + z1) / 2
        w = w.cut(tube(g["r"], s["r"] + 0.1, zm - g["half"], zm + g["half"]))
        os_ = self.M.ct["out_shaft"]                                    # slots for the output shaft's spline keys
        k, c = os_["keys"], os_["sleeve_slot_clearance"]
        for i in range(k["n"]):
            w = w.cut(rotz(box(s["bore"] - 0.2, k["r_outer"] + c, -k["width"] / 2 - c, k["width"] / 2 + c, z0 - 0.1, z1 + 0.1), 360 * i / k["n"]))
        return w

    def fork(self):
        """Rail along the module wall (with a window for the shifter's stem), the lock block
        with its two notches, and the tab the preselect springs push."""
        mp_, M = self.mp, self.M
        zm = sum(self.sleeve_z()) / 2
        rl, pd, tb = mp_["fork_rail"], mp_["fork_pad"], mp_["fork_tab"]
        z_top_rail = pd["z"][0] + 0.7
        z_bot = zm - rl["window_half"] - 0.6
        w = sector(rl["r"][0], rl["r"][1], rl["deg"][0], rl["deg"][1], z_bot, z_top_rail)
        w = w.cut(sector(rl["r"][0] - 0.1, rl["r"][1] + 0.1, *rl["window_deg"], zm - rl["window_half"], zm + rl["window_half"], 16))
        w = w.union(sector(rl["r"][0], rl["r"][1], 176, rl["deg"][0] + 1, pd["z"][0], z_top_rail))
        lim = tube(0, -pd["x"][0], pd["z"][0] - 1, pd["z"][1] + 1)
        w = w.union(box(pd["x"][0] - 0.2, pd["x"][1], -pd["y"], pd["y"], *pd["z"]).intersect(lim))
        w = w.union(box(tb["x"][0], tb["x"][1], tb["y"][0], tb["y"][1], *tb["z"]).intersect(lim))
        for zn in (M.notch["z_off"], M.notch["z_off"] + M.s_travel):
            w = w.cut(self.notch_cut(zn))
        return w

    def shifter(self):
        """Half ring in the sleeve's groove; its stem goes out through the fork's window, where
        a spring above and below joins it to the fork (the spec's fork spring)."""
        mp_ = self.mp
        zm = sum(self.sleeve_z()) / 2
        sh, rl = mp_["shifter"], mp_["fork_rail"]
        za = (zm - sh["half"], zm + sh["half"])
        w = sector(sh["r"][0], sh["r"][1], 90, 270, *za)
        return w.union(sector(sh["r"][0], rl["r"][1], *sh["stem_deg"], *za, 16))

    def notch_cut(self, zn):
        M, nt = self.M, self.M.notch
        x_face = self.mp["fork_pad"]["x"][0]                           # -8.7 (module frame)
        x_bot = x_face + nt["depth"]
        hw = nt["width"] / 2
        hb = hw - nt["depth"] * math.tan(math.radians(nt["draft_deg"]))
        prof = [(x_face - 1.0, zn - hw), (x_face, zn - hw), (x_bot, zn - hb), (x_bot, zn + hb), (x_face, zn + hw), (x_face - 1.0, zn + hw)]
        hy = nt["height"] / 2
        return cq.Workplane("XZ").polyline(prof).close().extrude(hy).translate((0, hy, 0)).union(
            cq.Workplane("XZ").polyline(prof).close().extrude(hy).translate((0, hy, 0)).mirror("XZ"))

    def slider(self):
        """Arm along the module wall (its pin runs in the button's cam slot) and the cage whose
        two walls hold the preselect springs either side of the fork's tab."""
        from orf.preselect_mech import cage_z
        sl = self.mp["slider"]
        ar, wl, pn = sl["arm"], sl["wall"], sl["pin"]
        (l0, l1), (h0, h1) = cage_z(self.M)
        z_arm0 = pn["z"] - pn["diameter"] / 2 - 0.4
        w = box(ar["x"][0], ar["x"][1], ar["y"][0], ar["y"][1], z_arm0, h1)
        for z0, z1 in ((l0, l1), (h0, h1)):
            w = w.union(box(wl["x"][0], wl["x"][1], wl["y"][0], ar["y"][1], z0, z1))
        r_in = self.mp["case"]["r"][0] - 0.1                            # outer face follows the module wall
        w = w.intersect(tube(0, r_in, z_arm0 - 1, h1 + 1))
        return w.cut(cq.Workplane("XZ").center(sum(ar["x"]) / 2, pn["z"]).circle(pn["diameter"] / 2).extrude(-5).translate((0, ar["y"][0] - 1, 0)))

    def slider_pin(self):
        sl = self.mp["slider"]
        pn = sl["pin"]
        return (cq.Workplane("XZ").center(sum(sl["arm"]["x"]) / 2, pn["z"]).circle(pn["diameter"] / 2)
                .extrude(-(pn["y"][1] - pn["y"][0])).translate((0, pn["y"][0], 0)))

    # ---- frame (fixed)
    def plate(self):
        M, fr = self.M, self.ps["frame"]
        pl = fr["plate"]
        w = tube(pl["r"][0], pl["r"][1], *pl["z"])
        sp = fr["spigot"]
        w = w.union(tube(sp["r"][0], sp["r"][1], sp["z_bottom"], pl["z"][0] + 0.01))
        ch = fr["channel"]
        for a in M.angs:
            for sgn in (1, -1):
                y0, y1 = sorted((sgn * ch["wall"][0], sgn * ch["wall"][1]))
                w = w.union(rotz(box(ch["r"][0], ch["r"][1], y0, y1, ch["z_bottom"], pl["z"][0] + 0.01), a))
        hk = fr["hooks"]
        for a in M.angs:
            ah = a + hk["deg_from_module"]
            ha = math.degrees(hk["width"] / 2 / hk["r"][0])
            w = w.union(sector(hk["r"][0], hk["r"][1], ah - ha, ah + ha, hk["lip_z"][0], pl["z"][1], 8))
            w = w.union(sector(hk["lip_r"], hk["r"][1], ah - ha, ah + ha, *hk["lip_z"], 8))
            w = w.union(sector(pl["r"][1] - 0.5, hk["r"][1], ah - ha, ah + ha, *pl["z"], 8))
        tn, arm = fr["tunnel"], fr["arm"]
        for s in M.st_angs:
            t = box(tn["u"][0], tn["u"][1], -tn["half"], tn["half"], -tn["half"], tn["half"])
            t = t.cut(box(tn["u"][0] - 0.1, tn["u"][1] + 0.1, -tn["bore_half"], tn["bore_half"], -tn["bore_half"], tn["bore_half"]))
            t = t.union(box(tn["u"][0], tn["u"][1], -1.0, 1.0, tn["half"] - 0.01, pl["z"][0] + 0.01))
            t = t.union(box(pl["r"][1] - 0.5, arm["r_outer"] + 0.5, -arm["width"] / 2, arm["width"] / 2, *pl["z"])
                        .intersect(tube(0, arm["r_outer"], pl["z"][0] - 1, pl["z"][1] + 1)))   # the end follows the housing's bore
            w = w.union(rotz(t, s))
        sp_ = fr["spring_post"]
        ha = math.degrees(sp_["width"] / 2 / sp_["r"][0])
        w = w.union(sector(sp_["r"][0], sp_["r"][1], sp_["deg"] - ha, sp_["deg"] + ha, ch["z_bottom"], pl["z"][0] + 0.01, 8))
        return w

    def housing(self):
        r = self.ps["frame"]["arm"]["r_outer"]
        return tube(r, r + 3.0, -15.0, 22.0)

    # ---- writer at face 2
    def cup(self):
        tr = self.M.c["writer"]["turret"]
        w = tube(tr["cup_inner"], tr["cup_outer"], -8.0, 1.5)              # goes on to the Geneva star at face 1 (not drawn)
        h = self.M.rod_w / 2 + 0.1
        return w.cut(box(tr["cup_inner"] - 0.5, tr["cup_outer"] + 0.5, -h, h, -h, h))

    def cam(self):
        h = self.M.rod_w / 2
        return poly(self.M.cam_xy[::4], -h, h).cut(cyl(0, 0, 3.25, -h - 0.1, h + 0.1))

    def rod_body(self):
        M = self.M
        h = M.rod_w / 2
        e = M.tip_rest
        r = self.M.rod["edge_r"]
        st = self.M.rod["stem"]
        body = box(M.r_base, e - 2.0, -h, h, -h, h).edges("|X").fillet(r)
        body = body.faces(">X").edges().fillet(st["root_r"])                # the shoulder round the stem
        stem = self._stem(e - 2.0, e - 1.0, st["d"] / 2, st["root_r"])
        return body.union(stem)

    @staticmethod
    def _stem(x0, x1, r, rr, n=12):
        """Round stem along +x from x0 to x1, radius r, with a fillet of radius rr into the face x = x0."""
        b = np.linspace(0, math.pi / 2, n)                             # fillet circle centred (x0 + rr, r + rr)
        arc = [(x0 + rr - rr * math.cos(t), r + rr - rr * math.sin(t)) for t in b]
        pts = [(x0 - 0.01, 0), (x0 - 0.01, r + rr), *arc, (x1, r), (x1, 0)]
        return cq.Workplane("XY").polyline(pts).close().revolve(360, (0, 0, 0), (1, 0, 0))

    def rod_cap(self):
        M = self.M
        h = M.rod_w / 2
        e = M.tip_rest
        st = self.M.rod["stem"]
        cap = box(e - 1.5, e, -h, h, -h, h).edges("|X").fillet(self.M.rod["edge_r"])
        cap = cap.faces(">X").edges().fillet(self.M.rod["tip_r"])          # the face that pushes: rounded rim
        return cap.cut(cq.Workplane("YZ").circle(st["d"] / 2 + st["gap"]).extrude(1.1).translate((e - 1.6, 0, 0)))


# ---------------------------------------------------------------------- instances and poses
# ---------------------------------------------------------------------- check
GUIDES = [  # (moving, guide, max gap [mm], what it means)
    ("ring", "plate", 0.12, "リング：隔壁の軸・つめ・ピンの案内の壁"),
    ("plunger_{k}", "plate", 0.07, "プランジャ：トンネル"),
    ("ppin_{k}", "ring", 0.03, "プランジャのピン：リングの窓の縁"),
    ("lockpin_{j}", "plate", 0.07, "ロックピン：隔壁の案内の壁"),
    ("lockpin_{j}", "case_{j}", 0.07, "ロックピン：モジュールの穴"),
    ("lockpin_{j}", "ring", 0.07, "ロックピンの足：リングの溝"),
    ("fork_{j}", "case_{j}", 0.12, "フォーク：モジュールの壁"),
    ("shifter_{j}", "sleeve_{j}", 0.07, "シフタ：スリーブの溝"),
    ("shifter_{j}", "fork_{j}", 0.12, "シフタの軸：フォークの窓"),
    ("slider_{j}", "case_{j}", 0.12, "予約スライダ：モジュールの壁"),
    ("spin_{j}", "button_{j}", 0.07, "予約スライダのピン：ボタンの溝カム"),
    ("sleeve_{j}", "oshaft_{j}", 0.07, "スリーブ：出力軸のスプライン"),
    ("ingear_{j}", "ringgear", 0.12, "入力歯車：リングギア"),
    ("pinion", "ringgear", 0.12, "動力のピニオン：リングギア"),
    *[(f"planet_{{j}}_{p}", "oshaft_{j}", 0.12, "遊星：太陽歯車") for p in range(3)],
    *[(f"planet_{{j}}_{p}", "pghouse_{j}", 0.12, "遊星：内歯車") for p in range(3)],
    *[(f"planet_{{j}}_{p}", "drum_{j}", 0.07, "遊星：キャリアのピン") for p in range(3)],
    ("drum_{j}", "bracket_{j}", 0.07, "ドラムの軸：受けの板"),
    ("pulleys_{j}", "bracket_{j}", 0.07, "ガイド滑車：軸"),
    ("button_{j}", "case_{j}", 0.12, "ボタン：モジュールの穴"),
    ("rod_body", "cup", 0.12, "押し棒：ターレットのカップ"),
    ("rod_body", "cam", 0.02, "押し棒：カム"),
    ("rod_cap", "rod_body", 0.12, "押し棒の先：押し棒"),
    ("input_{j}", "ingear_{j}", 0.07, "入力の爪：入力軸"),
]
FIXED_PARTS = ("case", "plate", "housing", "pg_housing", "bracket", "pulleys")
JOINED_SET = {frozenset((a.format(k=k, j=k), b.format(k=k, j=k))) for a, b in JOINED for k in range(4)}
_W = {}


def _setup(M, parts_shapes, inst):
    _W["M"], _W["shapes"], _W["inst"] = M, parts_shapes, inst


def _placed(name, pose):
    part = _W["inst"][name]
    sh = _W["shapes"][part]
    x, y, z, rz = pose
    return sh.moved(cq.Location(cq.Vector(x, y, z), cq.Vector(0, 0, 1), rz))


def _bb(s, m=0.06):
    b = s.BoundingBox()
    return (b.xmin - m, b.xmax + m, b.ymin - m, b.ymax + m, b.zmin - m, b.zmax + m)


def _hit(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3] and a[4] < b[5] and b[4] < a[5]


def check_frame(args):
    i, P = args
    M = _W["M"]
    names = list(P)
    S = {n: _placed(n, P[n]) for n in names}
    B = {n: _bb(S[n]) for n in names}
    hits = []
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a, b = names[x], names[y]
            if frozenset((a, b)) in JOINED_SET or not _hit(B[a], B[b]):
                continue
            if _W["inst"][a] in FIXED_PARTS and _W["inst"][b] in FIXED_PARTS and i > 0:
                continue                                              # fixed-fixed: checked in frame 0
            try:
                v = S[a].intersect(S[b]).Volume()
            except Exception:                                          # noqa: BLE001
                v = -1.0
            if v > 1e-3 or v < 0:
                hits.append([a, b, round(v, 4)])
    gaps = []
    for mv, gd, lim, what in GUIDES:
        for j in range(M.n):
            a, b = mv.format(j=j, k=j), gd.format(j=j, k=j)
            if a not in S or b not in S:
                continue
            if mv.startswith("ppin") and math.hypot(P[a][0], P[a][1]) < 1e-9 and P["ring"][3] > 1e-9:
                continue                                              # a pin at rest while another plunger turns the ring
            d = S[a].distance(S[b])
            gaps.append([a, b, round(d, 4), lim, what])
            if "{" not in mv and "{" not in gd:
                break
    return i, hits, gaps


def build_all(M):
    P = Parts(M)
    return {k: getattr(P, k)() for k in ("ring", "plunger", "plunger_pin", "lock_pin", "button", "case",
                                         "input_gear", "pinion", "ring_gear", "out_shaft", "planet", "pg_housing", "drum", "bracket", "pulleys",
                                         "input_disc", "sleeve", "shifter", "fork", "slider", "slider_pin", "plate", "housing", "cup", "cam",
                                         "rod_body", "rod_cap")}


def _init_worker():
    M = Mech(load_config())
    W = build_all(M)
    _setup(M, {k: w.val() for k, w in W.items()}, {n: p for n, p, *_ in instance_list(M)})


def run_check(frames_P, every=1, keep=None, procs=None):
    """Each worker builds the solids itself (OpenCascade's threads do not survive fork)."""
    idx = list(range(0, len(frames_P), every))
    if keep:
        idx = sorted(set(idx) | set(keep))
    ctx = mp.get_context("spawn")
    with ctx.Pool(procs or max(1, min(16, mp.cpu_count() - 2)), initializer=_init_worker) as pool:
        res = pool.map(check_frame, [(i, frames_P[i]) for i in idx], chunksize=4)
    return sorted(res)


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
    "ring": "反映リング（PETG）。隔壁の軸に乗り、下はつめ4つで受ける。窓4つ（プランジャのピンが押す縁）と、上面の溝4つ（ロックピンの足）",
    "plunger": "反映プランジャ ×4（PETG）。トンネルで案内。頭とつばが止め（行程 2.7）。耳にピンを圧入",
    "plunger_pin": "プランジャのピン ×4（鋼の平行ピン φ1.5×5.7。爪と同じ径）",
    "lock_pin": "ロックピン ×4（PETG か 真ちゅう）。下の足がリングの溝に入る。先は溝と同じ30°のくさび",
    "fork": "シフトフォーク ×4。モジュールの壁に沿う板（シフタの窓）、ロックの台（30°の溝2つ）、予約ばねのつめ",
    "slider": "予約スライダ ×4。腕のピンがボタンの溝カムに入り、ボタンの動きで上下する（ON から先は溝が平らで止まる）。かごの2枚の壁が、フォークのつめを予約ばね2本ではさむ",
    "slider_pin": "予約スライダのピン ×4（鋼 φ0.8）",
    "shifter": "シフタ ×4。スリーブの溝に入る半円。軸がフォークの窓を通り、上下のばねでフォークにつながる（仕様のフォークのばね。爪が山当たりしてもフォークは止まらない）",
    "plate": "面2の隔壁（固定）：リングの軸、リングを受けるつめ、ロックピンの案内、プランジャのトンネル、外筒への腕",
    "case": "モジュールのケース（簡略）。ケースの爪（ピン12本）、ボタンとロックピンの穴",
    "sleeve": "スリーブ（簡略）。両端に爪の穴12、中央にフォークの溝",
    "input_disc": "入力の爪（簡略。ピン12本）",
    "input_gear": "入力歯車 ×4（インボリュート、歯数18、m 0.8）と入力軸。入力の爪の円板に入る",
    "pinion": "動力のピニオン（歯数18、225° の中間軸）",
    "ring_gear": "動力のリングギア（内歯83、m 0.8）。4つの入力歯車をいつも同時に回す",
    "out_shaft": "出力軸 ×4：スリーブが乗るスプライン（キー3本）と、先端の太陽歯車（歯数12、m 0.5）",
    "planet": "遊星歯車 ×12（歯数12、m 0.5、各モジュール3つ）。キャリアのピン（鋼 φ1.5）で回る",
    "pg_housing": "遊星の内歯車（歯数36、固定）。モジュールのケースの上につながる",
    "drum": "遊星キャリアと巻き取りドラム（一体、半径5）。出力軸の 1/4 で回る（N2 = 4）",
    "bracket": "ドラムの軸の受けの板と、ガイド滑車の軸。腱を通す穴",
    "pulleys": "ガイド滑車 ×2（半径1.5、溝つき）。腱の向きを手首へ90°変える（絵では回転を止めて描いている）",
    "button": "ラッチのボタン（長さ6）。横の耳に予約スライダを動かす溝カム。ON/OFF の位置はハートカム（仕様、未作図）が持つ",
    "cup": "ターレットのカップ（面1の十字車まで続く筒）",
    "cam": "カム（ワンウェイB 内蔵）。押し棒の平らな端が乗る",
    "rod_body": "押し棒",
    "rod_cap": "押し棒の先（ばねで 0.5 mm 逃げる）",
    "housing": "前腕の外筒（簡略）",
}


def bought_list():
    """config/preselect_bought.yaml, then (same_as_v2) the power, writer and electronics groups of config/v2_bought.yaml."""
    import yaml
    cfg = pathlib.Path(__file__).resolve().parents[1] / "config"
    b = yaml.safe_load((cfg / "preselect_bought.yaml").read_text())
    g = list(b["groups"])
    if b.get("same_as_v2"):
        g += yaml.safe_load((cfg / "v2_bought.yaml").read_text())["groups"][1:]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    t0 = time.time()
    c = load_config()
    M = Mech(c)
    P = Parts(M)
    W = build_all(M)
    print(f"built {len(W)} parts {time.time() - t0:6.1f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    for k, w in W.items():
        if k in ("housing",):
            continue
        cq.exporters.export(w, str(OUT / f"{k}.step"))
        cq.exporters.export(w, str(OUT / f"{k}.stl"), tolerance=0.02, angularTolerance=0.2)
    # meshes
    for old in WEB.glob("*.json"):
        old.unlink()
    for k, w in W.items():
        (WEB / f"{k}.json").write_text(json.dumps(mesh(w, 0.03 if k in ("housing", "case", "plate") else 0.02)))
    # motion
    T = Timeline(M, fps=a.fps)
    fr = T.run(DEMO)
    FP = [poses(M, st) for st in fr]
    inst = instance_list(M)
    inst_part = {n: p for n, p, *_ in inst}
    # check
    check = None
    if not a.no_check:
        keyf = [i for i in range(1, len(fr)) if fr[i]["free"] != fr[i - 1]["free"] or fr[i]["facing"] != fr[i - 1]["facing"]
                or abs(fr[i]["th"] - fr[i - 1]["th"]) > 1e-9 and (fr[i]["th"] in (0.0,) or abs(fr[i]["eng"]) < 0.06)]
        res = run_check(FP, every=6 if a.quick else 2, keep=keyf)
        n_hit = sum(1 for _, h, _ in res if h)
        worst = {}
        for i, h, g in res:
            for mv, gd, d, lim, what in g:
                key = (mv.split("_")[0] if mv[-1].isdigit() else mv, gd.split("_")[0] if gd[-1].isdigit() else gd, what)
                w0 = worst.get(key)
                if w0 is None or d > w0[0]:
                    worst[key] = [d, lim, i, mv, gd]
        gaps = [dict(moving=k[0], guide=k[1], what=k[2], max_gap=v[0], limit=v[1], ok=v[0] <= v[1] + 1e-6, frame=v[2])
                for k, v in worst.items()]
        check = dict(frames_checked=len(res), frames_total=len(fr), frames_with_overlap=n_hit,
                     overlaps=[dict(frame=i, t=round(fr[i]["t"], 2), pairs=h) for i, h, _ in res if h][:40],
                     guides=gaps, ok=bool(n_hit == 0 and all(g["ok"] for g in gaps)),
                     checked=[i for i, _, _ in res],
                     per_frame={i: dict(hits=h, gaps=[x[:3] for x in g if x[2] > x[3] + 1e-6]) for i, h, g in res})
        print(f"check: {len(res)} frames, overlaps in {n_hit}, guides ok: {all(g['ok'] for g in gaps)}  {time.time() - t0:.0f} s")
        for g in gaps:
            print(f"  {g['what']:28s} max gap {g['max_gap']:.3f} (<= {g['limit']}) {'OK' if g['ok'] else 'NG'}")
        for o in check["overlaps"][:10]:
            print("  overlap", o)
    # animation file: moving instances only, float32 base64
    movers = [n for n, *_r, g in inst if g == "move"]
    arr = np.array([[FP[f][n] for n in movers] for f in range(len(fr))], float)
    spr = np.array([springs(M, st) for st in fr], float)
    state = [dict(t=round(st["t"], 3), text=st["text"], staged=st["staged"], active=st["active"], th=round(st["th"], 3),
                  eng=round(st["eng"], 3), free=st["free"], d=[round(x, 3) for x in st["d"]], tip=round(st["tip"], 3),
                  power=st["power"], facing=st["facing"], fork=[round(x, 3) for x in st["fork"]],
                  slider=[round(x, 3) for x in st["slider"]], b=[round(x, 3) for x in st["b"]], nc=st["n_commit"])
             for st in fr]
    pf = {}
    if check:
        for i, v in check.pop("per_frame").items():
            if v["hits"] or v["gaps"]:
                pf[str(i)] = v
    anim = dict(tendons=tendon_spec(M), fps=a.fps, n=len(fr), movers=movers, pose=b64f(arr.ravel()), springs=b64f(spr.ravel()), n_springs=spr.shape[1],
                fixed={n: FP[0][n] for n, *_r, g in inst if g == "fixed"}, state=state, check_frames=check["checked"] if check else [],
                problems=pf)
    if check:
        check.pop("checked")
    (WEB / "anim.json").write_text(json.dumps(anim, ensure_ascii=False, separators=(",", ":")))
    dc = M.design_checks()
    cf = M.commit_force()
    man = dict(
        parts=[dict(name=k, file=f"parts/{k}.json", note=NOTES.get(k, ""), size_mm=[round(x, 1) for x in (
            lambda b: (b.xlen, b.ylen, b.zlen))(W[k].val().BoundingBox())], count=sum(1 for _n, p, *_ in inst if p == k))
            for k in W],
        instances=[dict(name=n, part=p, index=i, rgba=col + [al], group=g) for n, p, i, col, al, g in inst],
        geometry=dict(module_angles=M.angs, station_angles=M.st_angs, center_radius=M.Rm, s_travel=M.s_travel,
                      face_r=M.face_r, notch_depth=M.notch["depth"], drop_deg=M.drop_deg, g=M.g,
                      plunger=dict(rest=M.p_rest, needed=M.p_need, bottom=M.p_bot,
                                   pre=M.p_need - M.ps["pre_press_margin"]),
                      ring_z=M.rg["z"], lockpin_z=M.lp["z"]),
        design=dc, force=dict(F_max=cf["F_max"], F_square_notch=cf["F_square_notch"], tip_spring=cf["tip_spring"],
                              pin_push=cf["pin_push_N"], mu=cf["mu"]),
        check=check, bought=bought_list())
    (WEB / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (RES / "preselect_mech.json").write_text(json.dumps(dict(design=dc, force=cf, check=check), ensure_ascii=False, indent=1))
    print("design ok:", dc["ok"], " commit force max %.2f N (square notch %.1f N)" % (cf["F_max"], cf["F_square_notch"]))
    print(f"-> {WEB}  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
