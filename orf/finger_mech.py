"""The finger's mechanism as exact geometry (mm): where each tendon strand goes, which body holds
each eyelet, wrap surface and anchor. orf/mjcf.py builds the MuJoCo tendons from it and
cad/build_finger.py the printable parts, so the strands drawn and simulated are the same.

Frames (as the MuJoCo bodies, mm): the world (palm) has the ABD axis on z through the origin and
the finger along +x. yoke = world turned by ABD about z. prox at (abd_offset, 0, 0) in the yoke,
mid at (L1, 0, 0) in prox, dist at (L2, 0, 0) in mid; the flexion joints turn about -y, so a
positive angle lifts +x toward +z (flexion side = +z).

Routing:
  - each joint is driven by its own pulley (radius R, on the distal body): strand t over the top
    (+z, flexes), strand b under the bottom (extends), ends anchored in the groove.
  - a strand of a more distal joint crosses a flexion joint exactly through its axis: it runs at
    z = 0 in its own lane (y), from an eyelet e behind the axis to one e ahead, and bends over the
    rounded corner (edge_r) of a notch in the pin (fixed to the proximal body). Its length does not
    depend on the joint angle except for the corner's rounding, so the joints are not coupled.
  - every flexion strand crosses the ABD axis on the axis line (x = y = 0) at its own height z,
    between an eyelet in the palm and one in the yoke: the length changes only to second order.
  - the ABD strands run around the ABD pulley (under the yoke) in the plane z = pulley_z.
  - the module side: each strand leaves its guide pulley (cad_train.pulley) axially; the wrist
    plate's eyelet (x = x_wrist) is on that line, so the sim's strand starts where the drawn one ends.
"""
from __future__ import annotations

import math

NAMES = ["ABD", "MCP", "PIP", "DIP"]
BODIES = ["world", "yoke", "prox", "mid", "dist"]
JOINT_BODY = {1: "prox", 2: "mid", 3: "dist"}           # body whose joint is flexion joint j
PROX_OF = {1: "yoke", 2: "prox", 3: "mid"}             # body that holds joint j's axis


def P(r, deg):
    a = math.radians(deg)
    return r * math.cos(a), r * math.sin(a)


class FingerMech:
    def __init__(self, cfg: dict):
        f, me = cfg["finger"], cfg["finger"]["mech"]
        self.cfg, self.me = cfg, me
        self.A = f["abd_offset"] * 1e3
        self.L = [l * 1e3 for l in f["lengths"]]          # [0, L1, L2, L3]
        self.R = [r * 1e3 for r in f["pulley_radius"]]
        self.rng = f["range_deg"]
        self.rt = me["strand_r"]
        self.ec = me["edge_r"] + me["strand_r"]              # strand centre radius around the notch corner
        self.e = me["eyelet_dist"]
        ab = me["abd"]
        self.zk = {"MCP": ab["z"]["MCP"], "PIP": ab["z"]["PIP"], "DIP": ab["z"]["DIP"]}
        self.zA = ab["pulley_z"]
        self.margin = me["anchor_margin_deg"]                # anchors: this far short of the groove end at the joint limit
        # lanes of the strands that cross a joint: {joint index: {(j, tag): y}}
        lm, lp = me["lanes"]["MCP"], me["lanes"]["PIP"]
        self.lanes = {1: {(2, "t"): lm[0], (2, "b"): lm[1], (3, "t"): lm[2], (3, "b"): lm[3]},
                      2: {(3, "t"): lp[0], (3, "b"): lp[1]}}
        # where each flexion joint's axis is in the body that holds it
        self.axis_in = {1: (self.A, 0.0, 0.0), 2: (self.L[1], 0.0, 0.0), 3: (self.L[2], 0.0, 0.0)}
        # module side (cad_train): strand points at the wrist, world (y, z) per module and tag
        mod, ct = cfg["module"], cfg["module"]["cad_train"]
        Rm, pu = mod["center_radius"], ct["pulley"]
        self.x_wrist = cfg["sim"]["x_wrist"] * 1e3
        self.wrist = {}
        for j, a in enumerate(cfg["forearm"]["angles"]["modules"]):
            u, v = (math.cos(math.radians(a)), math.sin(math.radians(a))), (-math.sin(math.radians(a)), math.cos(math.radians(a)))
            yl = pu["y"] + pu["r"]
            # t (reeled in by a positive drum turn) is the inner strand (x_l = -pulley.x), see tendon_paths
            for tag, xl in (("t", -pu["x"]), ("b", pu["x"])):
                self.wrist[(j, tag)] = ((Rm + xl) * u[0] + yl * v[0], (Rm + xl) * u[1] + yl * v[1])

    # ------------------------------------------------------------ anchors (old rule of orf/mjcf.py)
    def anchor_deg(self, j, tag):
        lo, hi = self.rng[j]
        m = self.margin
        if j == 0:
            s = 1 if tag == "t" else -1
            return s * (90 - hi - m)
        return (90 - hi - m) if tag == "t" else (-90 + m)

    # ------------------------------------------------------------ sites, wraps, tendons
    def build(self):
        """sites[body] = [(name, (x, y, z))], wraps[body] = [dict(name, axis, pos, r, half)],
        tendons[(j, tag)] = [('site', name) | ('geom', name, sidesite)]."""
        S = {b: [] for b in BODIES}
        W = {b: [] for b in BODIES}
        T = {}
        ab = self.me["abd"]
        R, e, ec = self.R, self.e, self.ec

        def site(body, name, p):
            S[body].append((name, tuple(float(v) for v in p)))
            return ("site", name)

        # ABD pulley (yoke, axis z)
        W["yoke"].append(dict(name="pul_0", axis="z", pos=(0, 0, self.zA), r=R[0], half=ab["pulley_half"]))
        site("yoke", "side_0t", (0, 20, self.zA))
        site("yoke", "side_0b", (0, -20, self.zA))
        # flexion pulleys (distal body, axis y at its origin); side sites in the proximal body
        for j in (1, 2, 3):
            W[JOINT_BODY[j]].append(dict(name=f"pul_{j}", axis="y", pos=(0, 0, 0), r=R[j], half=self.me["groove_half"]))
            ax = self.axis_in[j]
            site(PROX_OF[j], f"side_{j}t", (ax[0], 0, 20))
            site(PROX_OF[j], f"side_{j}b", (ax[0], 0, -20))
        # notch corners for the crossing strands (proximal body, axis y, centre just above the axis line)
        for i, lanes in self.lanes.items():
            ax = self.axis_in[i]
            for (j, tag), y in lanes.items():
                nm = f"edge_{i}_{j}{tag}"
                W[PROX_OF[i]].append(dict(name=nm, axis="y", pos=(ax[0], y, ec + 0.005), r=ec, half=self.me["slot_half"]))
                site(PROX_OF[i], f"eside_{i}_{j}{tag}", (ax[0] + 2, y, -2))   # below-ahead: MuJoCo then wraps on the right side up to 110°

        for j in range(4):
            for tag in ("t", "b"):
                s = 1 if tag == "t" else -1
                path = [("site", f"sl_{j}_{tag}"), ("site", f"wg_{j}_{tag}")]
                if j == 0:
                    path.append(site("world", f"palm_0{tag}", (ab["palm_eyelet_x"], s * R[0], self.zA)))
                    path.append(("geom", "pul_0", f"side_0{tag}"))
                    a = self.anchor_deg(0, tag)
                    path.append(site("yoke", f"end_0{tag}", (*P(R[0] + 0.3, a), self.zA)))
                else:
                    z = s * self.zk[NAMES[j]]
                    path.append(site("world", f"palm_{j}{tag}", (ab["palm_x"], 0, z)))
                    path.append(site("yoke", f"yoke_{j}{tag}", (ab["yoke_x"], 0, z)))
                    for i in range(1, j):                       # flexion joints crossed through the axis
                        y = self.lanes[i][(j, tag)]
                        ax = self.axis_in[i]
                        path.append(site(PROX_OF[i], f"ep_{i}_{j}{tag}", (ax[0] - e, y, 0)))
                        path.append(("geom", f"edge_{i}_{j}{tag}", f"eside_{i}_{j}{tag}"))
                        path.append(site(JOINT_BODY[i], f"ed_{i}_{j}{tag}", (e, y, 0)))
                    path.append(("geom", f"pul_{j}", f"side_{j}{tag}"))
                    a = self.anchor_deg(j, tag)
                    x, zz = P(R[j] + 0.3, a)
                    path.append(site(JOINT_BODY[j], f"end_{j}{tag}", (x, 0, zz)))
                T[(j, tag)] = path
        return S, W, T

    def wrist_sites(self, slider_back=None):
        """(name, (x, y, z)) of the wrist eyelets wg_j_tag (world) and the sliders' rest points."""
        sb = self.me["slider_back"] if slider_back is None else slider_back
        wg = [(f"wg_{j}_{t}", (self.x_wrist, *self.wrist[(j, t)])) for (j, t) in sorted(self.wrist)]
        sl = [(f"sl_{j}_{t}", (self.x_wrist - sb, *self.wrist[(j, t)])) for (j, t) in sorted(self.wrist)]
        return wg, sl
