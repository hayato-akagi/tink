"""Design 2 (案2) of the preselect / commit mechanism and the module, for printing:
no printed wall under 1.5 mm, fewer parts, one gear module (m 1.0), N2 = 1.

Values: config/v2.yaml. Frames as orf/preselect_mech.py: world z along the forearm
(+ toward the wrist), z = 0 the push-rod plane; module frame x away from the forearm axis.

Chain (driven by the writer motor alone, as design 1):
  writer motor -> rigid coupling -> centre shaft (phi 3)
  forward: one-way A -> G1 (36) -> G2 (12, one part with the Geneva driver; one-way C on its pin
           stops it turning back) -> Geneva star (8 slots, one part with the turret) -> turret angle A
  reverse: one-way B -> cam (G1 free on one-way A)
  cam (reverse, one-way B) -> rod (one rigid part, round nose) -> tip = tip_rest + lift
  at a module: tip -> button (heart cam) -> preselect slider (cam slot in the button's lug)
               -> the C-shaped steel leaf spring between the slider and the fork bends
  at a station: tip -> the ring's tooth (its face is the envelope of the nose for theta = g (d - d0))
  ring angle -> groove under each lock pin's peg -> pin drop -> forks free -> the leaf moves the fork
  the ring comes back by a straight steel leaf on top of the plate (a pin on the ring)
Power: input -> (ON) output = drum -> tendon -> finger joint (joint = drum x 5/8, N2 = 1).
"""
from __future__ import annotations

import math
import pathlib

import numpy as np
import yaml

from orf import involute
from orf.geneva import Geneva
from orf.leaf import CSpring, Leaf
from orf.writer import Cam

ROOT = pathlib.Path(__file__).resolve().parents[1]


def rot(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


class V2:
    def __init__(self, c: dict | None = None):
        c = c or yaml.safe_load((ROOT / "config" / "v2.yaml").read_text())
        self.c = c
        L = c["layout"]
        self.angs = list(L["module_angles"])
        self.n = len(self.angs)
        self.st_angs = [a + 180.0 / self.n for a in self.angs]
        self.Rm = L["module_radius"]
        g = c["gears"]
        self.m, self.alpha, self.bl = g["m"], g["alpha"], g["backlash"]
        self.z_s, self.z_r = g["z_small"], g["z_ring"]
        assert abs((self.z_r - self.z_s) * self.m / 2 - self.Rm) < 1e-9
        self.pin_ang = g["pinion_angle"]
        self.c_in = [involute.phase_external_in_ring(self.z_r, 0.0, self.z_s, math.radians(a)) for a in self.angs]
        self.c_pin = involute.phase_external_in_ring(self.z_r, 0.0, self.z_s, math.radians(self.pin_ang))
        tr = c["power"]["transfer"]                                   # centre gear (gearhead) -> layshaft gear (with the pinion)
        self.z_tc, self.z_tl = tr["z_center"], tr["z_lay"]
        assert abs((self.z_tc + self.z_tl) * self.m / 2 - self.Rm) < 1e-9
        self.c_lay = involute.phase_external_pair(self.z_tc, 0.0, self.z_tl, math.radians(self.pin_ang))
        w = c["writer"]
        self.cam = Cam.from_config(w["cam"])
        self.r_base = w["cam"]["base_radius"]
        self.rod = w["rod"]
        self.tip_rest = self.rod["tip_rest"]
        self.rod_w = self.rod["width"]
        self.rs = w["return_spring"]
        phi = np.linspace(0, 2 * math.pi, 1440, endpoint=False)
        r = self.r_base + self.cam.y(phi)
        self.cam_xy = np.stack([r * np.cos(phi), r * np.sin(phi)], 1)
        self.lat = c["latch"]
        self.cm = c["commit"]
        self.g = self.cm["deg_per_mm"]
        self.d0 = self.cm["d0"]
        self.lp = c["lock_pin"]
        self.R_lock = self.cm["groove"]["r_locked"]
        self.drop_max = self.cm["drop"]
        self.mo = c["module"]
        self.s_travel = self.mo["s_travel"]
        cs = self.mo["c_spring"]
        self.cs_cfg = cs
        self.cs = CSpring(cs["R"], cs["w"], cs["t"], cs["arc_deg"])
        self.s_slider = self.s_travel + 2 * cs["preload"]              # the slider overshoots the fork by the preload both ways
        self.ratio = self.s_slider / (self.lat["b_on"] - self.lat["b_off"])
        self.z_tip0 = cs["z_tip"]                                     # leaf tip (fork, OFF)
        self.z_root0 = cs["z_tip"] + cs["preload"]                    # leaf root (slider, OFF)
        rl = self.cm["return_leaf"]
        self.rl = rl
        self.rleaf = Leaf(rl["L"], rl["b"], rl["t"])
        self.rl_free = rl["pin"]["d"] / 2 + rl["gap"] + rl["t"] / 2 - rl["preload"]   # leaf centre line (unbent), from the pin's radial line
        self.jpd = c["demo"]["joint_per_drum"]
        wd = c["writer_drive"]                                         # motor -> G1 / G2 -> Geneva -> turret
        self.wd = wd
        self.z_g1 = wd["g1"]["z_teeth"]
        self.C_gen = (self.z_g1 + self.z_s) * self.m / 2
        ge = wd["geneva"]
        self.gen = Geneva(n=ge["slots"], C=self.C_gen, d_pin=ge["pin_d"], w_slot=ge["slot_w"], r_lock=ge["r_lock"], R_concave=ge["R_concave"])
        assert abs(360.0 / ge["slots"] - 180.0 / self.n) < 1e-9          # one index = module -> station
        self.g2_ang = wd["g2"]["angle"]
        self.g2_xy = (self.C_gen * math.cos(math.radians(self.g2_ang)), self.C_gen * math.sin(math.radians(self.g2_ang)))
        self.c_g2 = math.degrees(involute.phase_external_pair(self.z_g1, 0.0, self.z_s, math.radians(self.g2_ang)))
        self.pin_loc = self.g2_ang - self.c_g2                         # the driving pin's direction in G2's own frame
        # the dog teeth of the input part, in the input gear's own frame: at q_in = 0 they line up
        # with the case's dogs (module angle + k 36). The same offset for all four (z_ring / 4 is whole)
        pitch = 360.0 / self.mo["dogs"]["n"]
        offs = [(a - math.degrees(ci)) % pitch for a, ci in zip(self.angs, self.c_in)]
        assert max(offs) - min(offs) < 1e-6, offs
        self.dog_in_phase = offs[0]
        self.dog_pitch = pitch

    # ------------------------------------------------------------ writer
    def rod_lift(self, cam_rel: float) -> float:
        p = self.cam_xy @ rot(-math.degrees(cam_rel)).T
        m = np.abs(p[:, 1]) <= self.rod_w / 2
        return float(np.max(p[m, 0])) - self.r_base

    # ------------------------------------------------------------ commit ring
    def theta(self, d: float) -> float:
        """Ring angle [deg] for rod travel d [mm] at a station."""
        return self.g * max(0.0, d - self.d0)

    def drop(self, th: float) -> float:
        a, b = self.cm["drop_deg"]
        u = min(max((th - a) / (b - a), 0.0), 1.0)
        return self.drop_max * 0.5 * (1 - math.cos(math.pi * u))

    def d_max(self):
        return self.cam.lift + self.rod["tolerance"] + 0.3

    def rod_outline(self, d: float, inflate: float = 0.0, m: int = 24) -> np.ndarray:
        """Rod footprint in the station frame (u radial, v tangential) at travel d: rectangle
        behind the nose and the half disc of the nose."""
        nr = self.rod["nose_r"] + inflate
        uc = self.tip_rest - self.rod["nose_r"] + d
        h = self.rod_w / 2 + inflate
        t = np.linspace(-math.pi / 2, math.pi / 2, m)
        nose = np.stack([uc + nr * np.cos(t), nr * np.sin(t)], 1)
        back = self.r_base + d
        return np.vstack([[[back, -h]], nose, [[back, h]]])

    def c_defl(self, slider: float, fork: float) -> float:
        """C leaf: tip z minus root z [mm] (< 0: the tip is below the root, pulled up)."""
        return (self.z_tip0 + fork) - (self.z_root0 + slider)

    def ring_leaf_defl(self, th: float) -> float:
        """Return leaf: deflection at the pin [mm] for ring angle th [deg]."""
        rl = self.rl
        r, L = rl["pin"]["r"], rl["L"]
        a = math.radians(th)
        x = L - r * (1 - math.cos(a))                               # the pin's centre along the leaf (it slides inward a little)
        u = min(max(x / L, 0.0), 1.0)
        w = 0.5 * (3 * u * u - u ** 3)                              # cantilever shape, 1 at x = L
        dw = 1.5 * (2 * u - u * u) / L                              # its slope
        need = rl["pin"]["d"] / 2 + rl["gap"]                       # pin radius + gap, along the leaf's normal
        y_pin = r * math.sin(a)
        d = (rl["preload"] + y_pin) / w
        for _ in range(6):                                          # the leaf is tilted there: the gap along its normal
            d = (y_pin + need * math.sqrt(1 + (d * dw) ** 2) - (self.rl_free - rl["t"] / 2)) / w
        return d

    def engagement(self, th: float) -> float:
        """How deep the lock pin's blade is in the fork's notch [mm] (< 0: clear)."""
        return self.mo["fork_notch"]["depth"] - self.drop(th)

    # ------------------------------------------------------------ latch -> slider
    def slider_off(self, b: float) -> float:
        L = self.lat
        return -self.ratio * (min(max(b, L["b_off"]), L["b_on"]) - L["b_off"])

    # ------------------------------------------------------------ checks
    def rs_geom(self) -> dict:
        """Rod return spring, cup frame (the rod along +x), rod at rest. Each end hooks through a vertical hole
        in a horizontal tab round the tab's inner lip (t wide). Returns the loops' centres (x), the bearing
        faces (the holes' walls on the lip side), the body's ends and the hook-to-hook length (inside)."""
        fk, rs = self.rod["fork"], self.rs
        t, R = fk["t"], rs["hook_r"]
        xe, re = fk["tab_x"], rs["cup_post"]["r_e"]
        g = dict(z=rs["z"], R=R, rw=rs["wire_d"] / 2, t=t,
                 cx_rod=xe + t / 2, cx_post=-(re + t / 2),
                 bear_rod=xe + t, bear_post=-(re + t),
                 hole_rod=xe + t + rs["hole_d"] / 2, hole_post=-(re + t + rs["hole_d"] / 2))
        g["body"] = (g["cx_post"] + R + 0.3, g["cx_rod"] - R - 0.3)
        g["L_rest"] = g["bear_rod"] - g["bear_post"]
        return g

    def rs_force(self, d: float) -> float:
        """Return spring force [N] with the rod out by d [mm]."""
        g, rs = self.rs_geom(), self.rs
        return rs["Fi"] + rs["k"] * (g["L_rest"] + d - rs["L0"])

    def design_checks(self) -> dict:
        L, tol = self.lat, self.rod["tolerance"]
        tip_max = self.tip_rest + self.cam.lift
        d_nom = self.cam.lift
        th_min, th_nom, th_max = self.theta(d_nom - tol), self.theta(d_nom), self.theta(d_nom + tol)
        out = dict(
            knock_min=tip_max - tol, knock_max=tip_max + tol, needed=L["needed"], bottom=L["bottom"],
            knock_ok=tip_max - tol >= L["needed"] and tip_max + tol < L["bottom"],
            ring_deg=[th_min, th_nom, th_max], drop_deg=self.cm["drop_deg"],
            commit_ok=th_min >= self.cm["drop_deg"][1],
            clear_at_min=self.drop(th_min) - self.mo["fork_notch"]["depth"],
            ratio=self.ratio, s_travel=self.s_travel, s_slider=self.s_slider,
            dog_hold_step_deg=self.dog_pitch, joint_per_drum=self.jpd,
        )
        # preselect C leaf: force on the fork at the start (the most bent) and at the end of its travel
        p = self.cs_cfg["preload"]
        d_max = self.s_travel + p
        out["c_spring"] = dict(k=self.cs.k, F_end=self.cs.force(p), F_start=self.cs.force(d_max), stress_max=self.cs.stress(d_max),
                               R=self.cs.R, w=self.cs.w, t=self.cs.t, arc=self.cs_cfg["arc_deg"])
        # knock: the button drives the slider through the slot (slope = ratio), friction 0.2 on the slot
        beta = math.atan(self.ratio)
        out["knock_force"] = self.cs.force(d_max) * math.tan(beta + math.atan(0.2))
        rl = self.rl
        d0, d1 = self.ring_leaf_defl(0.0), self.ring_leaf_defl(th_max)
        out["return_leaf"] = dict(k=self.rleaf.k, F=[self.rleaf.force(d0), self.rleaf.force(d1)],
                                  torque=[self.rleaf.force(d0) * rl["pin"]["r"], self.rleaf.force(d1) * rl["pin"]["r"]],
                                  stress_max=self.rleaf.stress(d1), L=rl["L"], b=rl["b"], t=rl["t"])
        rs = self.rs
        D, dw = rs["od"] - rs["wire_d"], rs["wire_d"]
        F1 = self.rs_force(self.cam.lift + tol)
        C = D / dw
        tau = 8 * F1 * D / (math.pi * dw ** 3) * ((4 * C - 1) / (4 * C - 4) + 0.615 / C)
        g = self.rs_geom()
        out["rod_spring"] = dict(F=[self.rs_force(0.0), self.rs_force(self.cam.lift)], F_max=F1, k=rs["k"], L0=rs["L0"], Fi=rs["Fi"],
                                 L=[g["L_rest"], g["L_rest"] + self.cam.lift], tau_max=tau, od=rs["od"], wire=dw)
        out["ok"] = bool(out["knock_ok"] and out["commit_ok"])
        return out


# ---------------------------------------------------------------- the demo
class Timeline:
    """Every part's state, frame by frame, for the demo (writer motor and power motor only)."""

    def __init__(self, V: V2, fps: int | None = None):
        self.V = V
        self.fps = fps or V.c["demo"]["fps"]
        n = V.n
        self.st = dict(t=0.0, A=0.0, cam=0.0, drv=math.pi, sh=0.0, tip=V.tip_rest, b=[V.lat["b_off"]] * n, latch=[False] * n,
                       staged=[False] * n, active=[False] * n, th=0.0, fork=[0.0] * n, inp=0.0, out=[0.0] * n,
                       power=False, text="", facing=("m", 0))
        self.frames = []

    def _push(self):
        V, s = self.V, self.st
        f = {k: (list(v) if isinstance(v, list) else v) for k, v in s.items()}
        f["slider"] = [V.slider_off(b) for b in s["b"]]
        f["drop"] = V.drop(s["th"])
        f["eng"] = V.engagement(s["th"])
        f["sleeve"] = list(s["fork"])
        f["q"] = [o * V.jpd for o in s["out"]]                       # joint angles [deg] (drum turn x 5/8)
        f["c_defl"] = [V.c_defl(sl, fk) for sl, fk in zip(f["slider"], s["fork"])]
        f["leaf"] = V.ring_leaf_defl(s["th"])
        self.frames.append(f)
        s["t"] += 1.0 / self.fps

    def hold(self, sec, text=None, spin=0.0):
        if text:
            self.st["text"] = text
        n = max(1, int(round(sec * self.fps)))
        for _ in range(n):
            self._power_step(spin / n)
            self._push()

    def _power_step(self, dq):
        s = self.st
        if dq:
            s["inp"] += dq
            for j in range(self.V.n):
                if s["active"][j]:
                    s["out"][j] += dq

    def turret_to(self, A1, sec, text, spin=0.0):
        """Forward: the driver turns k whole revolutions (one per index), the star follows the Geneva law
        (it stands still while the lock disc holds it), the motor turns k/3 of a revolution (G1:G2 = 3)."""
        s, V = self.st, self.V
        s["text"] = text
        A0, t0, sh0 = s["A"], s["drv"], s["sh"]
        k = (A1 - A0) / (360.0 / V.gen.n)
        assert k > -1e-9 and abs(k - round(k)) < 1e-9, (A0, A1)
        k = int(round(k))
        psi0 = float(V.gen.star_angle(t0))
        sec = max(sec, 0.15 + 0.1 * k)                                 # motor ~ 200 rpm: 1/3 turn per index
        n = max(1, int(round(sec * self.fps)))
        for i in range(1, n + 1):
            t = t0 + 2 * math.pi * k * smooth(i / n)
            s["drv"] = t
            s["A"] = A0 + math.degrees(float(V.gen.star_angle(t)) - psi0)
            s["sh"] = sh0 + math.degrees(t - t0) * V.z_s / V.z_g1
            self._power_step(spin / n)
            self._push()
        s["A"] = A1

    def _rod(self, cam):
        s, V = self.st, self.V
        s["sh"] -= math.degrees((cam - s["cam"]) % (2 * math.pi))          # reverse: the shaft turns the cam (one-way B)
        s["cam"] = cam
        s["tip"] = V.tip_rest + V.rod_lift(cam)

    def knock(self, j, sec, text, spin=0.0):
        V, s = self.V, self.st
        L = V.lat
        s["text"] = text
        n = max(2, int(round(sec * self.fps)))
        switched = False
        for i in range(1, n + 1):
            self._rod(2 * math.pi * i / n)
            rest = L["b_on"] if s["latch"][j] else L["b_off"]
            b = max(rest, min(s["tip"], L["bottom"]))
            if b >= L["needed"] and not switched:
                switched = True
                s["latch"][j] = not s["latch"][j]
                s["staged"][j] = s["latch"][j]
            rest = L["b_on"] if s["latch"][j] else L["b_off"]
            s["b"][j] = max(rest, min(s["tip"], L["bottom"]))
            self._power_step(spin / n)
            self._push()
        self._rod(0.0)

    def commit(self, sec, text):
        """Rod up at a station (the ring turns, the pins drop), the forks follow the staged
        states while the pins are clear, the rod comes back (the pins drop in again)."""
        V, s = self.V, self.st
        s["text"] = text
        cam = V.cam
        t_top = cam.dwell + cam.rise + cam.top / 2
        n_up = max(2, int(round(0.35 * sec * self.fps)))
        n_hold = max(2, int(round(0.30 * sec * self.fps)))
        n_dn = max(2, int(round(0.35 * sec * self.fps)))
        for i in range(1, n_up + 1):
            self._rod(t_top * smooth(i / n_up))
            s["th"] = V.theta(s["tip"] - V.tip_rest)
            self._push()
        f0 = list(s["fork"])
        f1 = [-V.s_travel if x else 0.0 for x in s["staged"]]
        for i in range(1, n_hold + 1):
            u = smooth(min(1.0, 1.6 * i / n_hold))
            if V.engagement(s["th"]) < -0.1:
                s["fork"] = [a + (b - a) * u for a, b in zip(f0, f1)]
            self._push()
        s["active"] = list(s["staged"])
        for i in range(1, n_dn + 1):
            self._rod(t_top + (2 * math.pi - t_top) * smooth(i / n_dn))
            s["th"] = V.theta(s["tip"] - V.tip_rest)
            self._push()
        self._rod(0.0)
        s["th"] = 0.0

    def power(self, deg, sec, text):
        """Input turns by whole dog pitches (so the input's dogs stop in line with the case's)."""
        s, V = self.st, self.V
        q = round(deg / V.dog_pitch) * V.dog_pitch
        s["power"] = True
        s["text"] = text
        n = max(2, int(round(sec * self.fps)))
        q0 = s["inp"]
        for i in range(1, n + 1):
            dq = q0 + q * (i / n - 0.5 * math.sin(2 * math.pi * i / n) / math.pi) - s["inp"]   # ease in and out
            self._power_step(dq)
            self._push()
        s["power"] = False

    def run(self):
        V = self.V
        a, st = V.angs, V.st_angs
        k = V.jpd
        self.hold(0.6, "はじめ：全部のクラッチが OFF（ケースの爪にかみ合って止まっている）。指はまっすぐ")
        self.turret_to(a[1], 0.5, "ターレットを MCP へ")
        self.knock(1, 1.2, "予約：MCP のボタンをノック（押し棒の丸い先がボタンを押す。予約スライダが 5 mm 下がり、C 形の板ばねがたわむ。フォークはロックピンが止めている）")
        self.turret_to(a[2], 0.5, "ターレットを PIP へ")
        self.knock(2, 1.2, "予約：PIP のボタンをノック")
        self.turret_to(st[2], 0.4, "ターレットを反映の位置へ（PIP と DIP の間。ゼネバは前へだけ回る）")
        self.commit(2.2, "反映：押し棒の先がリングの歯を押してリングを回す → ロックピンが下がる → 板ばねがフォークを動かし、MCP・PIP のスリーブが入力の爪にかみ合う")
        self.hold(0.3, "反映が終わった：MCP と PIP が ON（リングは戻しの板ばねで戻る）")
        self.power(72, 2.0, f"動力：ドラムが 72° 回り、腱が MCP と PIP を {72 * k:.0f}° 曲げる（ドラム半径 5 / 指の滑車 8）")
        self.turret_to(a[1] + 360.0, 0.6, "ターレットを MCP へ")
        self.knock(1, 1.2, "予約：MCP を OFF に")
        self.turret_to(a[3] + 360.0, 0.6, "ターレットを DIP へ")
        self.knock(3, 1.2, "予約：DIP を ON に")
        self.turret_to(st[3] + 360.0, 0.4, "ターレットを反映の位置へ（DIP と ABD の間）")
        self.commit(2.2, "反映：MCP のスリーブがケースの爪へ（MCP は止まって保持される）、DIP のスリーブが入力の爪へ")
        self.power(72, 2.0, f"動力：PIP と DIP だけが曲がる（MCP は {72 * k:.0f}° のまま止まっている）")
        self.turret_to(a[1] + 720.0, 0.8, "ターレットを MCP へ")
        self.knock(1, 1.2, "予約：MCP をもう一度 ON に")
        self.turret_to(st[1] + 720.0, 0.4, "ターレットを反映の位置へ")
        self.commit(2.2, "反映：MCP・PIP・DIP が ON")
        self.power(-72, 2.0, "動力を逆に回す：3つの関節がいっしょに伸びる")
        self.hold(0.6, "おわり：PIP だけ 45° 曲がったまま")
        return self.frames


def instance_list(V: V2):
    """(name, part, colour, alpha, group) for every placed solid. group: fixed | move."""
    PINK, BLUE, GREY, ORANGE = [0.85, 0.2, 0.75], [0.15, 0.35, 0.9], [0.6, 0.62, 0.66], [0.95, 0.55, 0.15]
    YELLOW, DARK, TEAL, FRAME = [0.95, 0.75, 0.1], [0.35, 0.36, 0.4], [0.1, 0.6, 0.6], [0.55, 0.58, 0.62]
    STEEL = [0.86, 0.36, 0.1]
    L = [("plate", "plate", FRAME, 0.55, "fixed")]
    for j in range(V.n):
        L += [(f"case_{j}", "case", GREY, 0.25, "fixed"), (f"input_{j}", "input", ORANGE, 1, "move"),
              (f"output_{j}", "output", TEAL, 1, "move"), (f"sleeve_{j}", "sleeve", DARK, 1, "move"),
              (f"shifter_{j}", "shifter", [0.5, 0.52, 0.58], 1, "move"), (f"fork_{j}", "fork", [0.42, 0.44, 0.5], 1, "move"),
              (f"slider_{j}", "slider", BLUE, 1, "move"), (f"button_{j}", "button", [0.55, 0.57, 0.62], 1, "move"),
              (f"lockpin_{j}", "lock_pin", YELLOW, 1, "move"), (f"cspring_{j}", "c_spring", STEEL, 1, "move"),
              (f"bracket_{j}", "bracket", GREY, 0.45, "fixed"),
              (f"pulley_{j}_0", "pulley", [0.75, 0.76, 0.8], 1, "fixed"), (f"pulley_{j}_1", "pulley", [0.75, 0.76, 0.8], 1, "fixed")]
    L += [("ringgear", "ring_gear", ORANGE, 1, "move"), ("pinion", "input", ORANGE, 1, "move"),
          ("ring", "ring", PINK, 1, "move"), ("cup", "cup", BLUE, 0.35, "move"), ("cam", "cam", [0.25, 0.5, 1], 1, "move"),
          ("rod", "rod", [0.05, 0.25, 0.85], 1, "move"), ("ringleaf", "ring_leaf", STEEL, 1, "move"),
          ("rspring", "rod_spring", [0.75, 0.76, 0.8], 1, "move"),
          ("tr_center", "transfer_center", ORANGE, 1, "move"), ("tr_lay", "transfer_lay", ORANGE, 1, "move"),
          ("layshaft", "layshaft", [0.7, 0.72, 0.76], 1, "move"), ("gearhead", "gearhead", [0.42, 0.44, 0.48], 1, "fixed"),
          ("ghshaft", "gearhead_shaft", [0.7, 0.72, 0.76], 1, "move"),
          ("pmotor", "power_motor", [0.62, 0.64, 0.68], 1, "fixed"), ("wmotor", "writer_motor", [0.78, 0.66, 0.3], 1, "fixed"),
          ("wplate", "writer_plate", FRAME, 0.55, "fixed"), ("gpin", "g2_pin", [0.7, 0.72, 0.76], 1, "fixed"),
          ("screw_0", "screw", [0.45, 0.46, 0.5], 1, "fixed"), ("screw_1", "screw", [0.45, 0.46, 0.5], 1, "fixed"),
          ("coupling", "coupling", [0.72, 0.74, 0.8], 1, "move"), ("wshaft", "writer_shaft", [0.7, 0.72, 0.76], 1, "move"),
          ("g1", "g1", [0.2, 0.62, 0.35], 1, "move"), ("g2", "g2", [0.15, 0.5, 0.3], 1, "move"),
          ("oneway_a", "oneway", [0.3, 0.3, 0.33], 1, "move"), ("oneway_b", "oneway", [0.3, 0.3, 0.33], 1, "move"),
          ("oneway_c", "oneway", [0.3, 0.3, 0.33], 1, "move")]
    COLLAR = [0.35, 0.75, 0.45]
    L += [(f"icollar_{j}", "input_collar", COLLAR, 1, "fixed") for j in range(V.n)]
    L += [("laycollar", "lay_collar", COLLAR, 1, "fixed"), ("pincollar", "pinion_collar", COLLAR, 1, "fixed")]
    HOUSE, BOLT = [0.62, 0.66, 0.72], [0.3, 0.31, 0.34]
    L += [("hs_mid", "housing_mid", HOUSE, 0.18, "fixed"), ("hs_writer", "housing_writer", HOUSE, 0.18, "fixed"),
          ("hs_motor", "housing_motor", HOUSE, 0.18, "fixed"), ("gplate", "gear_plate", FRAME, 0.55, "fixed")]
    for k in range(4):
        L += [(f"m3_{k}", "screw_m3", BOLT, 1, "fixed")]
    for nm, _deg, kind in fastener_spots(V):
        L += [(nm, kind, BOLT, 1, "fixed")]
    return L


def fastener_spots(V: V2):
    """(instance name, pose, part) of every M2 screw and nut (housing joints and the case ears)."""
    hs = V.c["housing"]
    seg, b, bt = hs["segments"], hs["boss"], hs["bolt"]
    rb = b["r_bolt"]
    out = []

    def at(deg, z, rz=None):
        a = math.radians(deg)
        return [rb * math.cos(a), rb * math.sin(a), z, deg if rz is None else rz]
    z_pl1 = V.c["plate"]["z"][1]
    z_mid1 = seg["mid"]["z"][1]
    for k, d in enumerate(seg["mid"]["top"]["deg"]):                              # face-2 bulkhead -> mid tube (the shelf)
        out.append((f"j1_bolt_{k}", at(d, z_pl1 + 0.02), "bolt_m2x6"))
        out.append((f"j1_nut_{k}", at(d, z_mid1 - b["wall"] - bt["nut_h"] - 0.02, d + 90), "nut_m2"))
    for k, d in enumerate(seg["mid"]["bottom"]["deg"]):                           # writer bulkhead: mid tube / writer tube
        z0 = seg["mid"]["z"][0]
        out.append((f"j2_bolt_{k}", at(d, seg["writer"]["z"][1] - b["h_head"] - 0.02), "bolt_m2x12"))
        out.append((f"j2_nut_{k}", at(d, z0 + b["wall"] + 0.02), "nut_m2"))
    for k, d in enumerate(seg["writer"]["bottom"]["deg"]):                        # gearhead bulkhead: writer tube / motor tube
        z0 = seg["writer"]["z"][0]
        out.append((f"j3_bolt_{k}", at(d, seg["motor"]["z"][1] - b["h_head"] - 0.02), "bolt_m2x12"))
        out.append((f"j3_nut_{k}", at(d, z0 + b["wall"] + 0.02), "nut_m2"))
    ea = hs["case_ear"]
    zb = V.mo["bracket"]["z"][1]
    for j, a in enumerate(V.angs):                                                # case ears: bracket + pillar + ear + pad
        ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
        for q, sg in enumerate((1, -1)):
            x, y = V.Rm + ea["x"], sg * ea["y"]
            X, Y = x * ca - y * sa, x * sa + y * ca
            out.append((f"ear_bolt_{j}_{q}", [X, Y, zb + 0.02, a], "bolt_m2x25"))
            st = min(V.st_angs, key=lambda s_: abs((math.degrees(math.atan2(Y, X)) - s_ + 180) % 360 - 180))
            out.append((f"ear_nut_{j}_{q}", [X, Y, z_mid1 - b["wall"] - bt["nut_h"] - 0.02, st + 90], "nut_m2"))   # in the shelf's side slot
    return out


DEFORM = {"c_spring": [0, 0, 1], "ring_leaf": [0, 1, 0], "rod_spring": [1, 0, 0]}     # part -> local direction its deflection moves it


def deflections(V: V2, f: dict) -> dict:
    """Deflection [mm] of each leaf instance in this frame (see DEFORM and Parts.weights)."""
    d = {f"cspring_{j}": f["c_defl"][j] for j in range(V.n)}
    d["ringleaf"] = f["leaf"]
    d["rspring"] = f["tip"] - V.tip_rest
    return d


def strand_z(V: V2):
    """Heights of the two tendon strands on the drum: (b: paid out by a positive turn, t: reeled in)."""
    dz = V.mo["tendon"]["strand_dz"]
    z0 = V.mo["drum"]["z"][0]
    return z0 + dz[0], z0 + dz[1]


def pulley_spots(V: V2):
    """(x in the module frame, z) of the guide pulleys' centres: b at +x (lower strand), t at -x (upper)."""
    pu = V.mo["pulley"]
    zb, zt = strand_z(V)
    rb = pu["r"] + V.mo["tendon"]["r"]                           # the wire passes under the pulley, its axis r below
    return [(pu["x"], zb + rb), (-pu["x"], zt + rb)]


def tendon_anchor(V: V2):
    """Where each strand ends in the drum (drum frame at drum angle 0), b then t: the wire's axis from
    the end of the wrap (on the drum, r = R) into the hole: A (core surface), M (r_up, inward at in_deg
    from the wrap's tangent), K (straight up to the top flange's underside), Q (top face, r_exit)."""
    td, dr, an = V.mo["tendon"], V.mo["drum"], V.mo["anchor"]
    R = dr["r"]
    core = R - td["r"]
    out = []
    for sgn, z, wd in zip((1, -1), strand_z(V), td["wrap_deg"]):
        w = math.radians(wd)
        a0 = 0.0 if sgn > 0 else math.pi
        al = a0 - sgn * w                                          # angle where the wrap ends (the anchor)
        er = np.array([math.cos(al), math.sin(al)])
        tb = sgn * np.array([math.sin(al), -math.cos(al)])        # along the wire, away from the free end
        ph = math.radians(an["in_deg"])
        d = math.cos(ph) * tb - math.sin(ph) * er                   # into the drum
        A = core * er
        # |A + s d| = r_up  ->  s^2 + 2 s (A.d) + |A|^2 - r_up^2 = 0 (first crossing)
        b, c = A @ d, A @ A - an["r_up"] ** 2
        sM = -b - math.sqrt(b * b - c)
        M = A + sM * d
        um = M / np.linalg.norm(M)
        zk = dr["z"][1] - dr["flange_t"]
        out.append(dict(sgn=sgn, z=z, a_end=a0, wrap=w, alpha=al,
                        R=[R * er[0], R * er[1], z], A=[A[0], A[1], z], M=[M[0], M[1], z], K=[M[0], M[1], zk],
                        Q=[an["r_exit"] * um[0], an["r_exit"] * um[1], dr["z"][1]], dir_in=[d[0], d[1], 0.0]))
    return out


def tendon_paths(V: V2, m_arc=48):
    """The two strands of each module's tendon loop in the module frame (mm), from where they start on
    the drum to the wrist plate, and the sign of their motion for a positive drum turn (+1: paid out)."""
    pu, td, dr = V.mo["pulley"], V.mo["tendon"], V.mo["drum"]
    R = dr["r"]
    rb = pu["r"] + td["r"]                                       # the wire's axis round the pulley
    out = []
    for sgn, z, wd in zip((1, -1), strand_z(V), td["wrap_deg"]):
        w = math.radians(wd)
        x = sgn * pu["x"]
        a0 = 0.0 if sgn > 0 else math.pi
        arc = [(R * math.cos(a0 - sgn * w * (1 - t)), R * math.sin(a0 - sgn * w * (1 - t)), z) for t in np.linspace(0, 1, m_arc)]
        yc, zc = pu["y"], z + rb
        bend = [(x, yc + rb * math.sin(b), zc - rb * math.cos(b)) for b in np.linspace(0, math.pi / 2, 12)]
        path = arc + [(x, 0.0, z)] + bend + [(x, yc + rb, td["end_z"])]
        an = tendon_anchor(V)[0 if sgn > 0 else 1]
        hole = [an["R"], an["A"], an["M"], an["K"], an["Q"], [an["Q"][0], an["Q"][1], an["Q"][2] + V.mo["anchor"]["sleeve"]["h"]]]
        out.append(dict(pts=[[round(v, 4) for v in p] for p in path], sign=sgn,
                        wrap=dict(R=R, z=z, a_end=a0, w0=w, n_arc=m_arc,
                                  hole=[[round(float(v), 4) for v in p] for p in hole])))
    return out


def ring_leaf_root(V: V2):
    """Pose of the return leaf's local frame: x along the pin's radial line (from the root at the far
    side, r = L - r_pin), y toward +theta."""
    rl = V.rl
    a = rl["pin"]["deg"]
    r0 = rl["L"] - rl["pin"]["r"]
    return [-r0 * math.cos(math.radians(a)), -r0 * math.sin(math.radians(a)), 0.0, a]


def _mpose(V, j, dz=0.0, spin=0.0):
    a = V.angs[j]
    return [V.Rm * math.cos(math.radians(a)), V.Rm * math.sin(math.radians(a)), dz, a + spin]


def _radial(a, u, z=0.0):
    return [u * math.cos(math.radians(a)), u * math.sin(math.radians(a)), z, a]


def poses(V: V2, f: dict) -> dict:
    P = {"plate": [0, 0, 0, 0]}
    for j in range(V.n):
        a = V.angs[j]
        P[f"case_{j}"] = _mpose(V, j)
        P[f"bracket_{j}"] = _mpose(V, j)
        P[f"icollar_{j}"] = _mpose(V, j)
        P[f"input_{j}"] = [*_mpose(V, j)[:3], math.degrees(V.c_in[j]) + f["inp"]]
        P[f"output_{j}"] = _mpose(V, j, 0.0, f["out"][j])
        P[f"sleeve_{j}"] = _mpose(V, j, f["sleeve"][j], f["out"][j])
        P[f"shifter_{j}"] = _mpose(V, j, f["sleeve"][j])
        P[f"fork_{j}"] = _mpose(V, j, f["fork"][j])
        P[f"slider_{j}"] = _mpose(V, j, f["slider"][j])
        P[f"button_{j}"] = _radial(a, f["b"][j] - V.lat["b_off"])
        P[f"lockpin_{j}"] = _radial(a, -f["drop"])
        P[f"cspring_{j}"] = _mpose(V, j, f["slider"][j])              # the root moves with the slider
        for k, (xl, z) in enumerate(pulley_spots(V)):
            ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
            pu = V.mo["pulley"]
            P[f"pulley_{j}_{k}"] = [V.Rm * ca + xl * ca - pu["y"] * sa, V.Rm * sa + xl * sa + pu["y"] * ca, z, a]
    P["ringgear"] = [0, 0, 0, f["inp"] * V.z_s / V.z_r]
    pa = math.radians(V.pin_ang)
    P["pinion"] = [V.Rm * math.cos(pa), V.Rm * math.sin(pa), 0, math.degrees(V.c_pin) + f["inp"]]
    P["laycollar"] = P["pincollar"] = [V.Rm * math.cos(pa), V.Rm * math.sin(pa), 0, V.pin_ang]
    P["tr_lay"] = [V.Rm * math.cos(pa), V.Rm * math.sin(pa), 0, math.degrees(V.c_lay) + f["inp"]]
    P["layshaft"] = list(P["tr_lay"])
    P["tr_center"] = [0, 0, 0, -f["inp"] * V.z_tl / V.z_tc]
    P["ghshaft"] = list(P["tr_center"])
    for k in ("gearhead", "pmotor", "wmotor", "wplate", "gpin"):
        P[k] = [0, 0, 0, 0]
    wd = V.wd
    sx = V.c["power"]["writer_motor"]["screws_x"]
    P["screw_0"], P["screw_1"] = [sx, 0, 0, 0], [-sx, 0, 0, 0]
    sh = f["sh"]
    P["coupling"] = [0, 0, 0, sh]
    P["wshaft"] = [0, 0, 0, sh]
    cz = V.c["writer"]["cam"]["z"]
    P["oneway_b"] = [0, 0, cz[1] - wd["oneway"]["L"], f["A"] - math.degrees(f["cam"])]   # its outer ring sits in the cam (1 mm out below)
    g1 = math.degrees(f["drv"] - math.pi) * V.z_s / V.z_g1
    P["g1"] = [0, 0, 0, g1]
    P["oneway_a"] = [0, 0, wd["g1"]["hub"]["z"][0], g1]
    gx, gy = V.g2_xy
    P["g2"] = [gx, gy, 0, V.c_g2 - math.degrees(f["drv"] - math.pi)]
    P["oneway_c"] = [gx, gy, wd["g2"]["face"][0], P["g2"][3]]
    for k in ("hs_mid", "hs_writer", "hs_motor", "gplate"):
        P[k] = [0, 0, 0, 0]
    gp, gs = V.c["housing"]["gear_plate"], V.c["power"]["gearhead"]["screws"]
    for k in range(gs["n"]):
        a = math.radians(gs["deg0"] + 360.0 * k / gs["n"])
        P[f"m3_{k}"] = [gs["pcd"] / 2 * math.cos(a), gs["pcd"] / 2 * math.sin(a), gp["z"][1] - gp["screw"]["cbore_depth"] + 0.02, 0]
    for nm, pose, _kind in fastener_spots(V):
        P[nm] = pose
    P["ring"] = [0, 0, 0, f["th"]]
    P["cup"] = [0, 0, 0, f["A"]]
    P["cam"] = [0, 0, 0, f["A"] - math.degrees(f["cam"])]
    P["rod"] = _radial(f["A"], f["tip"] - V.tip_rest)
    P["ringleaf"] = ring_leaf_root(V)
    P["rspring"] = [0, 0, 0, f["A"]]                                 # stretches with the rod (DEFORM)
    return P


def tendon_line(V: V2, j: int, p: dict, th_deg: float) -> np.ndarray:
    """World polyline (mm) of one strand (a tendon_paths entry) of module j at drum angle th_deg: from the
    top of the crimp sleeve, down the drum's hole, round the wrap (w = w0 - sign*th), past the guide
    pulley to the wrist plate. The first two points are the sleeve's axis."""
    W, s, th = p["wrap"], p["sign"], math.radians(th_deg)
    c, sn = math.cos(th), math.sin(th)
    hole = np.array(W["hole"], float)[::-1]                      # sleeve top -> Q -> K -> M -> A -> R
    hole = np.c_[c * hole[:, 0] - sn * hole[:, 1], sn * hole[:, 0] + c * hole[:, 1], hole[:, 2]]
    w = max(0.0, W["w0"] - s * th)
    m = max(2, int(math.ceil(w / math.radians(2.0))))
    a = W["a_end"] - s * w * (1 - np.linspace(0, 1, m + 1))
    arc = np.c_[W["R"] * np.cos(a), W["R"] * np.sin(a), np.full(m + 1, W["z"])]
    rest = np.array(p["pts"][W["n_arc"]:], float)
    pts = np.r_[hole[:-1], arc, rest]                            # hole[-1] (R) == arc[0]
    keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6]
    pts = pts[keep]
    ga = math.radians(V.angs[j])
    cg, sg = math.cos(ga), math.sin(ga)
    return np.c_[V.Rm * cg + cg * pts[:, 0] - sg * pts[:, 1], V.Rm * sg + sg * pts[:, 0] + cg * pts[:, 1], pts[:, 2]]


def resample(pts: np.ndarray, step: float = 0.05):
    """Points every `step` mm along a polyline, and their arclength."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    t = np.arange(0, cum[-1] + 1e-9, step)
    return np.c_[[np.interp(t, cum, pts[:, k]) for k in range(3)]].T, t


def wire_gaps(lines: list, r: float, self_sep: float = 2.0):
    """Closest approach of the strands' axes: between different strands, and of each strand with itself
    (points more than self_sep*pi*r... apart along it, i.e. a wrap lying on itself). [(a, b, distance)]"""
    S = [resample(L) for L in lines]
    out = []
    for i, (P, t) in enumerate(S):
        for k in range(i, len(S)):
            Q, u = S[k]
            best = np.inf
            for c0 in range(0, len(P), 400):
                d = np.linalg.norm(P[c0:c0 + 400, None, :] - Q[None, :, :], axis=2)
                if k == i:
                    d[np.abs(t[c0:c0 + 400, None] - u[None, :]) < self_sep] = np.inf
                best = min(best, float(d.min()))
            out.append((i, k, best))
    return out
