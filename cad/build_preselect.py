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

from orf import shapes
from orf.params import load_config
from orf.preselect_mech import DEMO, Mech, Timeline, rot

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
        w = box(pp["rest"], pp["head"]["u"][1], -h, h, -h, h)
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
        M, b = self.M, self.mp["button"]
        return box(M.b_off, M.b_off + b["length"], -b["width"] / 2, b["width"] / 2, -b["height"] / 2, b["height"] / 2)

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

    def shaft(self):
        cd = self.mp["case_disc"]
        return tube(0, self.mp["shaft_r"], self.mp["case"]["z"][0], cd["z"][1])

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
        g = s["groove"]
        zm = (z0 + z1) / 2
        return w.cut(tube(g["r"], s["r"] + 0.1, zm - g["half"], zm + g["half"]))

    def fork(self):
        mp_, M = self.mp, self.M
        z0, z1 = self.sleeve_z()
        zm = (z0 + z1) / 2
        ar, rl, pd = mp_["fork_arm"], mp_["fork_rail"], mp_["fork_pad"]
        za = (zm - ar["half"], zm + ar["half"])
        w = sector(ar["r"][0], ar["r"][1], 90, 270, *za)
        w = w.union(sector(ar["r"][0], rl["r"][1], rl["deg"][0], rl["deg"][1], *za))
        z_top_rail = pd["z"][0] + 0.7
        w = w.union(sector(rl["r"][0], rl["r"][1], rl["deg"][0], rl["deg"][1], za[0], z_top_rail))
        w = w.union(sector(rl["r"][0], rl["r"][1], 176, rl["deg"][1], pd["z"][0], z_top_rail))
        lim = tube(0, -pd["x"][0], pd["z"][0] - 1, pd["z"][1] + 1)
        w = w.union(box(pd["x"][0] - 0.2, pd["x"][1], -pd["y"], pd["y"], *pd["z"]).intersect(lim))
        st, tb = mp_["fork_stem"], mp_["fork_tab"]
        w = w.union(box(*st["x"], -st["y"], st["y"], pd["z"][1] - 0.1, tb["z"][0] + 0.1))
        w = w.union(box(*tb["x"], -tb["y"], tb["y"], *tb["z"]).intersect(tube(0, -pd["x"][0], tb["z"][0] - 1, tb["z"][1] + 1)))
        for zn in (M.notch["z_off"], M.notch["z_off"] + M.s_travel):
            w = w.cut(self.notch_cut(zn))
        return w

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
        sl, st = self.mp["slider"], self.mp["fork_stem"]
        x0, x1 = sl["x"]
        z0, z1 = sl["z"]
        wl = sl["wall"]
        lim = tube(0, -self.mp["fork_pad"]["x"][0], z0 - 1, z1 + 3)
        w = box(x0, x1, -sl["y"], sl["y"], z0, z1).intersect(lim)
        w = w.cut(box(x0 - 0.5, x1 - 0.25, -sl["y"] + 0.5, sl["y"] - 0.5, z0 + wl, z1 - wl))
        w = w.cut(box(x0 - 0.5, st["x"][1] + 0.15, -st["y"] - 0.1, st["y"] + 0.1, z0 - 0.1, z0 + wl + 0.1))
        ear = box(x1 - 1.0, x1, -sl["ear"] / 2, sl["ear"] / 2, z1, z1 + 1.4)
        ear = ear.cut(cq.Workplane("XZ").center(x1 - 0.5, z1 + 0.8).circle(0.3).extrude(2).translate((0, 1, 0)))
        return w.union(ear)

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
        return box(M.r_base, e - 2.0, -h, h, -h, h).union(box(e - 2.0 - 0.01, e - 1.0, -0.6, 0.6, -0.6, 0.6))

    def rod_cap(self):
        M = self.M
        h = M.rod_w / 2
        e = M.tip_rest
        return box(e - 1.5, e, -h, h, -h, h).cut(box(e - 1.6, e - 0.5, -0.7, 0.7, -0.7, 0.7))


# ---------------------------------------------------------------------- instances and poses
def module_pose(M, j, dz=0.0, spin=0.0):
    a = M.angs[j]
    return [M.Rm * math.cos(math.radians(a)), M.Rm * math.sin(math.radians(a)), dz, a + spin]


def radial_pose(a, u, z=0.0):
    return [u * math.cos(math.radians(a)), u * math.sin(math.radians(a)), z, a]


def instance_list(M):
    """(name, part, index, colour, alpha, group) for every placed solid."""
    L = []
    L.append(("housing", "housing", 0, FRAME, 0.10, "fixed"))
    L.append(("plate", "plate", 0, FRAME, 0.55, "fixed"))
    for j in range(M.n):
        L += [(f"case_{j}", "case", j, GREY, 0.22, "fixed"), (f"shaft_{j}", "shaft", j, STEEL, 1, "fixed"),
              (f"input_{j}", "input_disc", j, ORANGE, 1, "move"), (f"sleeve_{j}", "sleeve", j, DARK, 1, "move"),
              (f"fork_{j}", "fork", j, [0.42, 0.44, 0.5], 1, "move"), (f"slider_{j}", "slider", j, BLUE, 1, "move"),
              (f"button_{j}", "button", j, [0.55, 0.57, 0.62], 1, "move"), (f"lockpin_{j}", "lock_pin", j, YELLOW, 1, "move")]
    for k in range(M.n):
        L += [(f"plunger_{k}", "plunger", k, PINK, 1, "move"), (f"ppin_{k}", "plunger_pin", k, STEEL, 1, "move")]
    L += [("ring", "ring", 0, PINK, 1, "move"), ("cup", "cup", 0, BLUE, 0.35, "move"), ("cam", "cam", 0, [0.25, 0.5, 1], 1, "move"),
          ("rod_body", "rod_body", 0, [0.05, 0.25, 0.85], 1, "move"), ("rod_cap", "rod_cap", 0, [0.05, 0.25, 0.85], 1, "move")]
    return L


def poses(M, st):
    """Pose of every instance in one frame of the Timeline."""
    P = {"housing": [0, 0, 0, 0], "plate": [0, 0, 0, 0]}
    A = M.angs[0] + st["tur"]
    for j in range(M.n):
        P[f"case_{j}"] = module_pose(M, j)
        P[f"shaft_{j}"] = module_pose(M, j)
        P[f"input_{j}"] = module_pose(M, j, 0.0, st["in_ang"])
        fz = st["fork"][j]
        P[f"sleeve_{j}"] = module_pose(M, j, fz, st["sleeve_ang"][j])
        P[f"fork_{j}"] = module_pose(M, j, fz)
        P[f"slider_{j}"] = module_pose(M, j, st["slider"][j])
        P[f"button_{j}"] = radial_pose(M.angs[j], st["b"][j] - M.b_off)
        P[f"lockpin_{j}"] = radial_pose(M.angs[j], -M.drop(st["th"]))
    for k in range(M.n):
        P[f"plunger_{k}"] = radial_pose(M.st_angs[k], st["d"][k])
        P[f"ppin_{k}"] = radial_pose(M.st_angs[k], st["d"][k])
    P["ring"] = [0, 0, 0, st["th"]]
    P["cup"] = [0, 0, 0, A]
    P["cam"] = [0, 0, 0, A - math.degrees(st["cam_rel"])]
    P["rod_body"] = radial_pose(A, st["body_tip"] - M.tip_rest)
    P["rod_cap"] = radial_pose(A, st["tip"] - M.tip_rest)
    return P


def springs(M, st, parts: Parts):
    """End points of the springs (drawn as coils, not solids)."""
    out = []
    mp_ = M.mp
    tb, sl = mp_["fork_tab"], mp_["slider"]
    xm = sum(mp_["fork_stem"]["x"]) / 2
    for j in range(M.n):
        a = math.radians(M.angs[j])
        cx, cy = M.Rm * math.cos(a), M.Rm * math.sin(a)
        X = cx + xm * math.cos(a)
        Y = cy + xm * math.sin(a)
        fz, sz = st["fork"][j], st["slider"][j]
        out.append([X, Y, sl["z"][0] + sl["wall"] + sz, X, Y, tb["z"][0] + fz, 0.45])     # below the tab
        out.append([X, Y, tb["z"][1] + fz, X, Y, sl["z"][1] - sl["wall"] + sz, 0.45])     # above the tab
    pp, tn = M.pp, M.ps["frame"]["tunnel"]
    for k in range(M.n):
        s = math.radians(M.st_angs[k])
        u0 = pp["collar"]["u"][1] + st["d"][k]
        out.append([u0 * math.cos(s), u0 * math.sin(s), 0, tn["u"][0] * math.cos(s), tn["u"][0] * math.sin(s), 0, 1.9])
    tbr, post = M.rg["tab"], M.ps["frame"]["spring_post"]
    r = sum(tbr["r"]) / 2
    a0 = math.radians(tbr["deg"] + math.degrees(tbr["width"] / 2 / tbr["r"][0]) + st["th"])
    a1 = math.radians(post["deg"] - math.degrees(post["width"] / 2 / post["r"][0]))
    z = sum(tbr["z"]) / 2
    out.append([r * math.cos(a0), r * math.sin(a0), z, r * math.cos(a1), r * math.sin(a1), z, 0.6])
    return out


# ---------------------------------------------------------------------- check
GUIDES = [  # (moving, guide, max gap [mm], what it means)
    ("ring", "plate", 0.12, "リング：隔壁の軸・つめ・ピンの案内の壁"),
    ("plunger_{k}", "plate", 0.07, "プランジャ：トンネル"),
    ("ppin_{k}", "ring", 0.03, "プランジャのピン：リングの窓の縁"),
    ("lockpin_{j}", "plate", 0.07, "ロックピン：隔壁の案内の壁"),
    ("lockpin_{j}", "case_{j}", 0.07, "ロックピン：モジュールの穴"),
    ("lockpin_{j}", "ring", 0.07, "ロックピンの足：リングの溝"),
    ("fork_{j}", "case_{j}", 0.12, "フォーク：モジュールの壁"),
    ("fork_{j}", "sleeve_{j}", 0.07, "フォーク：スリーブの溝"),
    ("slider_{j}", "case_{j}", 0.12, "予約スライダ：モジュールの壁"),
    ("slider_{j}", "fork_{j}", 0.12, "予約スライダ：フォークの軸"),
    ("sleeve_{j}", "shaft_{j}", 0.07, "スリーブ：軸"),
    ("button_{j}", "case_{j}", 0.12, "ボタン：モジュールの穴"),
    ("rod_body", "cup", 0.12, "押し棒：ターレットのカップ"),
    ("rod_body", "cam", 0.02, "押し棒：カム"),
    ("rod_cap", "rod_body", 0.12, "押し棒の先：押し棒"),
    ("input_{j}", "shaft_{j}", 0.12, "入力の爪：軸"),
]
JOINED = {frozenset(("plunger_%d" % k, "ppin_%d" % k)) for k in range(4)}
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
            if frozenset((a, b)) in JOINED or not _hit(B[a], B[b]):
                continue
            if _W["inst"][a] in ("case", "shaft", "plate", "housing") and _W["inst"][b] in ("case", "shaft", "plate", "housing") and i > 0:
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
    return {k: getattr(P, k)() for k in ("ring", "plunger", "plunger_pin", "lock_pin", "button", "case", "shaft",
                                         "input_disc", "sleeve", "fork", "slider", "plate", "housing", "cup", "cam",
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
    "fork": "シフトフォーク ×4（仕様のフォークに、案内の板・ロックの溝2つ・予約ばねの軸とつめを足したもの）",
    "slider": "予約スライダ ×4。ベルクランク（仕様、ここでは未作図）が耳を動かす。中に予約ばね2本",
    "plate": "面2の隔壁（固定）：リングの軸、リングを受けるつめ、ロックピンの案内、プランジャのトンネル、外筒への腕",
    "case": "モジュールのケース（簡略）。ケースの爪（ピン12本）、ボタンとロックピンの穴",
    "sleeve": "スリーブ（簡略）。両端に爪の穴12、中央にフォークの溝",
    "input_disc": "入力の爪（簡略。ピン12本）",
    "shaft": "モジュールの軸（簡略）",
    "button": "ラッチのボタン（ハートカムは未作図）",
    "cup": "ターレットのカップ（面1の十字車まで続く筒）",
    "cam": "カム（ワンウェイB 内蔵）。押し棒の平らな端が乗る",
    "rod_body": "押し棒",
    "rod_cap": "押し棒の先（ばねで 0.5 mm 逃げる）",
    "housing": "前腕の外筒（簡略）",
}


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
    spr = np.array([springs(M, st, P) for st in fr], float)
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
    anim = dict(fps=a.fps, n=len(fr), movers=movers, pose=b64f(arr.ravel()), springs=b64f(spr.ravel()), n_springs=spr.shape[1],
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
        check=check)
    (WEB / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (RES / "preselect_mech.json").write_text(json.dumps(dict(design=dc, force=cf, check=check), ensure_ascii=False, indent=1))
    print("design ok:", dc["ok"], " commit force max %.2f N (square notch %.1f N)" % (cf["F_max"], cf["F_square_notch"]))
    print(f"-> {WEB}  {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
