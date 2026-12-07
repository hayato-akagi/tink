"""Cross-section layout of the forearm: dimensions, clearance checks and 2D
drawings (face 1, ring layer, face 2, two side sections). Lengths in mm.
Global frame: forearm axis = z (elbow 0 -> wrist), section angles measured
from +x. Modules at 0/90/180/270 deg, Geneva driver at 45 deg, pinion at 225 deg.
"""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge
import numpy as np

from .geneva import Geneva
from .writer import Cam

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "Noto Serif CJK JP", "DejaVu Sans"]

C_POWER = "#e07b00"     # power path (orange)
C_MODULE = "#8c8c8c"    # modules (grey)
C_ON = "#2ca02c"        # ON (green)
C_WRITER = "#1f5fbf"    # writer (blue)
C_WALL = "#333333"


def polar(r, deg):
    a = math.radians(deg)
    return np.array([r * math.cos(a), r * math.sin(a)])


def rot(P, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return P @ np.array([[c, s], [-s, c]])


class Layout:
    def __init__(self, cfg: dict, rings: dict):
        self.cfg = cfg
        fa, wr, mod = cfg["forearm"], cfg["writer"], cfg["module"]
        self.R_in = fa["inner_diameter"] / 2
        self.R_out = fa["outer_diameter"] / 2
        self.ang = fa["angles"]
        self.gen = Geneva.from_config(wr["geneva"])
        g = wr["geneva"]
        self.pin_hole = g["pin_mount_options"][g["pin_mount"]]["hole_diameter"]
        self.pin_hole_spec = g["pin_mount_options"]["press_fit"]["hole_diameter"]
        self.wall = fa["print"]["wall_min"]
        self.cam = Cam.from_config(wr["cam"])
        self.cam_spec = Cam.from_config(wr["cam"], r_base=wr["cam"]["base_radius_spec"])
        self.rod = wr["push_rod"]
        self.turret = wr["turret"]
        self.mod = mod
        self.rings = rings                       # m, z_ring, z_small, r_ring, r_small
        self.ow = cfg["parts"]["one_way"]
        self.g12 = wr["gears_G1G2"]
        self.r_shaft = cfg["parts"]["shaft_center"]["diameter_mm"] / 2
        self.r_layshaft = 2.5                    # 中間軸 φ5（推定）
        self.lift_prop = wr["cam"].get("lift_proposed", wr["cam"]["lift"])

    # ------------------------------------------------------------ derived radii
    def crank_boss(self, hole):
        return self.gen.a + hole / 2 + self.wall

    @property
    def r_g12_tip(self):
        m, z = self.g12["module"], self.g12["teeth"]
        return m * z / 2 + m

    def ring_radii(self):
        m = self.rings["m"]
        return dict(tip_in=self.rings["r_ring"] - m, root=self.rings["r_ring"] + 1.25 * m,
                    small_tip=self.rings["r_small"] + m)

    # ------------------------------------------------------------ checks
    def checks(self):
        """List of (面, 項目, すきま[mm], 下限[mm], 説明)."""
        G, Rin, cm = self.gen, self.R_in, self.cfg["forearm"]["clearance_min"]
        rr = self.ring_radii()
        rc = self.mod["center_radius"]; rmod = self.mod["diameter"] / 2
        out = []
        add = lambda face, item, gap, lim, note="": out.append(
            dict(face=face, item=item, clearance=round(gap, 3), limit=lim,
                 ok=gap >= lim, note=note))
        # face 1
        add("面1", "ピンの通り道 と 前腕の内壁", Rin - (G.C + G.a + G.d_pin / 2), cm)
        add("面1", "駆動車の腕の先（φ3ピンを圧入、仕様どおり）と 内壁",
            Rin - (G.C + self.crank_boss(self.pin_hole_spec)), cm, "腕の先＝ピンの穴＋肉厚1.2")
        add("面1", "駆動車の腕の先（M2ねじ＋φ3スリーブ、提案）と 内壁",
            Rin - (G.C + self.crank_boss(self.pin_hole)), cm)
        add("面1", "駆動車の腕の回る範囲 と 中心軸φ3",
            G.C - self.crank_boss(self.pin_hole) - self.r_shaft, cm, "腕は十字車の肘側の面を回る")
        add("面1", "十字車の溝の奥（材料の始まり）と 中心軸の穴",
            G.slot_bottom - self.cfg["writer"]["geneva"]["star_bore"] / 2, self.wall,
            f"溝の奥の材料は中心から {G.slot_bottom:.2f}（ピン中心の最接近は {G.slot_inner:.2f}）。肉厚の下限と比べる")
        add("面1", "十字車 と 中間軸（225°, r=26）", rc - self.r_layshaft - G.b, cm)
        d_lay = np.linalg.norm(polar(G.C, self.ang["driver"]) - polar(rc, self.ang["pinion"]))
        add("面1", "駆動車の腕 と 中間軸", d_lay - self.crank_boss(self.pin_hole) - self.r_layshaft, cm)
        add("面1", "ロック円盤 と 十字車の凹み（ロックのすきま）", G.R_concave - G.r_lock, 0.2,
            "ガタの元。0.2〜0.3が印刷の目安")
        tr = self.cfg["drive"]["transfer"]
        r_lay = tr["module"] * tr["z_layshaft"] / 2
        r_cen = tr["module"] * tr["z_center"] / 2
        add("受け渡し", "中間軸の歯車の歯先 と 内壁", Rin - (rc + r_lay + tr["module"]), cm,
            "動力モーターは中心にしか置けないため、この段は増速になる")
        add("受け渡し", "中心と中間軸の中心距離（歯数から）", -abs(r_lay + r_cen - rc), 0.0,
            "0 なら中心距離 26 ちょうど")
        # gear layer (G1/G2)
        add("G1・G2", "G2 の歯先 と 内壁", Rin - (G.C + self.r_g12_tip), cm)
        add("G1・G2", "G1 の歯底 と ワンウェイA の外径（G1 のハブの肉厚）",
            self.g12["module"] * self.g12["teeth"] / 2 - 1.25 * self.g12["module"] - self.ow["od_mm"] / 2,
            self.wall)
        add("G1・G2", "G1 の歯先 と 中間軸", rc - self.r_layshaft - self.r_g12_tip, cm)
        # ring layer
        add("リング", "リングの外周（歯底＋肉厚2） と 内壁", Rin - (rr["root"] + self.mod["ring_gear"]["rim"]), cm,
            "リングは5つのかみ合いで芯が出る（浮動）。軸方向は薄いすべり板で受ける")
        add("リング", "入力歯車の歯先 と リングの中心の筒（ターレット r=%.1f）" % self.turret["cup_outer"],
            rc - rr["small_tip"] - self.turret["cup_outer"], cm)
        d_pm = 2 * rc * math.sin(math.radians(22.5))
        add("リング", "ピニオン と 隣の入力歯車（歯先どうし）", d_pm - 2 * rr["small_tip"], cm)
        # face 2
        add("面2", "モジュールの外周 と 内壁", Rin - (rc + rmod), cm, "モジュールは動かない")
        add("面2", "モジュールどうし", 2 * rc * math.sin(math.radians(45)) - 2 * rmod, cm)
        add("面2", "押し棒の先（静止） と OFF のボタン", self.mod["latch"]["button_off"]
            - math.hypot(self.rod["tip_rest"], self.rod["width"] / 2), cm, "ターレットが回るときのすきま")
        add("面2", "カムの最大半径（提案の行程4.5） と カップの内側",
            self.turret["cup_inner"] - (self.cam.r_base + self.lift_prop), cm)
        add("面2", "カムの基礎円 と ワンウェイB（仕様：基礎円4.0）",
            self.cam_spec.r_base - self.ow["od_mm"] / 2, self.wall, "カムの肉厚")
        add("面2", "カムの基礎円 と ワンウェイB（提案：基礎円4.5）",
            self.cam.r_base - self.ow["od_mm"] / 2, self.wall, "カムの肉厚")
        add("面2", "カップの外側 と 押し棒の先（静止）", self.rod["tip_rest"] - self.turret["cup_outer"], 0.0,
            "押し棒の先がカップから出ていればよい")
        return out

    # ------------------------------------------------------------ drawing helpers
    def _wall(self, ax):
        ax.add_patch(Wedge((0, 0), self.R_out, 0, 360, width=self.R_out - self.R_in,
                           fc="#d9d9d9", ec=C_WALL, lw=0.8, alpha=0.6))

    def _gear(self, ax, c, r_pitch, m, color, label=None, internal=False, lw=1.0):
        ax.add_patch(Circle(c, r_pitch, fill=False, ec=color, lw=lw, ls="-"))
        ax.add_patch(Circle(c, r_pitch + (-m if internal else m), fill=False, ec=color, lw=0.5, ls=":"))
        ax.add_patch(Circle(c, r_pitch + (1.25 * m if internal else -1.25 * m), fill=False, ec=color, lw=0.5, ls=":"))
        if label:
            ax.annotate(label, c, fontsize=7, ha="center", va="center", color=color)

    def _setup(self, ax, title):
        ax.set_aspect("equal")
        ax.set_xlim(-42, 42); ax.set_ylim(-42, 42)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="#bbb", lw=0.4); ax.axvline(0, color="#bbb", lw=0.4)
        ax.set_xlabel("mm"); ax.grid(alpha=0.2)

    # ------------------------------------------------------------ faces
    def draw_face1(self, ax, theta_deg: float = 180.0):
        G = self.gen
        self._setup(ax, "面1（書き込み面）：ゼネバ機構  駆動車は45°、止まり位置")
        self._wall(ax)
        drv = self.ang["driver"]
        th = math.radians(theta_deg)
        psi = float(G.star_angle(th))
        B = G.star_boundary(0.05)
        B = rot(rot(B, math.degrees(psi)), drv)
        ax.plot(B[:, 0], B[:, 1], ".", ms=0.6, color=C_WRITER)
        dc = polar(G.C, drv)
        # crank arm swept circle, pin path, lock disc
        ax.add_patch(Circle(dc, G.C - 0 if False else self.crank_boss(self.pin_hole), fill=False,
                            ec=C_WRITER, ls="--", lw=0.7))
        ax.add_patch(Circle(dc, self.crank_boss(self.pin_hole_spec), fill=False, ec="red", ls=":", lw=0.7))
        ax.add_patch(Circle(dc, G.a, fill=False, ec=C_WRITER, ls="-.", lw=0.5))
        need, _, _ = G.relief()
        pin_dir = math.degrees(math.atan2(G.a * math.sin(th), -G.a * math.cos(th))) + drv
        ax.add_patch(Wedge(dc, G.r_lock, pin_dir + math.degrees(need), pin_dir - math.degrees(need) + 360,
                           fc=C_WRITER, alpha=0.25, ec=C_WRITER))
        pin = dc + rot(np.array([[-G.a * math.cos(th), G.a * math.sin(th)]]), drv)[0]
        ax.add_patch(Circle(pin, G.d_pin / 2, fc=C_WRITER))
        ax.add_patch(Circle((0, 0), self.r_shaft, fc="k"))
        ax.add_patch(Circle(polar(self.mod["center_radius"], self.ang["pinion"]), self.r_layshaft, fc=C_POWER))
        ax.annotate("中間軸\n(動力)", polar(self.mod["center_radius"], self.ang["pinion"]) + [0, -6],
                    fontsize=7, ha="center", color=C_POWER)
        ax.annotate("十字車", (0, -9), fontsize=7, ha="center", color=C_WRITER)
        ax.annotate("駆動車\nロック円盤", dc, fontsize=7, ha="center", color=C_WRITER)
        ax.annotate("青破線：腕の回る範囲（M2ねじ＋スリーブ）", (-40, 38), fontsize=7, color=C_WRITER)
        ax.annotate("赤点線：φ3ピン圧入の腕（壁まで0.16）", (-40, 35), fontsize=7, color="red")
        ax.annotate("薄青の扇：ロック円盤（ピン側に逃げ）", (-40, 32), fontsize=7, color=C_WRITER)
        for deg in self.ang["modules"]:
            ax.add_patch(Circle(polar(self.mod["center_radius"], deg), self.mod["diameter"] / 2,
                                fill=False, ec=C_MODULE, ls=":", lw=0.5))

    def draw_ring(self, ax):
        self._setup(ax, "リングギアの面：ピニオン（225°）と入力歯車4個")
        self._wall(ax)
        m = self.rings["m"]
        self._gear(ax, (0, 0), self.rings["r_ring"], m, C_POWER, internal=True)
        rr = self.ring_radii()
        ax.add_patch(Circle((0, 0), rr["root"] + self.mod["ring_gear"]["rim"], fill=False, ec=C_POWER, lw=1.2))
        rc = self.mod["center_radius"]
        for deg in self.ang["modules"]:
            self._gear(ax, polar(rc, deg), self.rings["r_small"], m, C_POWER, f"入力\n{deg}°")
        self._gear(ax, polar(rc, self.ang["pinion"]), self.rings["r_small"], m, C_POWER, "ピニオン")
        ax.add_patch(Wedge((0, 0), self.turret["cup_outer"], 0, 360,
                           width=self.turret["cup_outer"] - self.turret["cup_inner"], fc=C_WRITER, alpha=0.5))
        ax.add_patch(Circle((0, 0), self.r_shaft, fc="k"))
        ax.annotate("ターレットの筒", (0, 12.5), fontsize=7, ha="center", color=C_WRITER)
        ax.annotate(f"リング m{m} z{self.rings['z_ring']}／小歯車 z{self.rings['z_small']}",
                    (0, -39.5), fontsize=7, ha="center", color=C_POWER)

    def draw_face2(self, ax, states=(1, 0, 0, 0), turret_deg=0.0, knock=False):
        self._setup(ax, "面2（ラッチ面）：モジュール、ボタン、押し棒、カム（提案寸法）")
        self._wall(ax)
        rc, L = self.mod["center_radius"], self.mod["latch"]
        for deg, on in zip(self.ang["modules"], states):
            c = polar(rc, deg)
            ax.add_patch(Circle(c, self.mod["diameter"] / 2, fc=C_ON if on else C_MODULE, alpha=0.35, ec="k", lw=0.6))
            tip = L["button_on"] if on else L["button_off"]
            if knock and abs((deg - turret_deg + 180) % 360 - 180) < 1:
                tip = L["bottom"]
            w = L["width"]
            P = np.array([[tip, -w / 2], [rc - 6, -w / 2], [rc - 6, w / 2], [tip, w / 2]])
            ax.add_patch(Polygon(rot(P, deg), fc=C_ON if on else C_MODULE, ec="k", lw=0.5))
            ax.annotate("ON" if on else "OFF", polar(rc + 3, deg), fontsize=8, ha="center", va="center")
        # cam (rotated so that the rest position faces the rod)
        th = np.linspace(0, 2 * math.pi, 721)
        lift = self.lift_prop
        cam = Cam(self.cam.r_base, lift, self.cam.rise, self.cam.top, self.cam.fall, self.cam.law)
        rcam = cam.r_base + cam.y(th)
        cang = math.radians(turret_deg) - th + (math.pi if knock else 0)
        ax.fill(rcam * np.cos(cang), rcam * np.sin(cang), fc=C_WRITER, alpha=0.4, ec=C_WRITER)
        ax.add_patch(Circle((0, 0), self.ow["od_mm"] / 2, fill=False, ec="k", lw=0.6, ls="--"))
        ax.add_patch(Circle((0, 0), self.r_shaft, fc="k"))
        ax.add_patch(Wedge((0, 0), self.turret["cup_outer"], 0, 360,
                           width=self.turret["cup_outer"] - self.turret["cup_inner"], fc=C_WRITER, alpha=0.25))
        y_rod = lift if knock else 0.0
        r0 = cam.r_base + y_rod
        w = self.rod["width"]
        P = np.array([[r0, -w / 2], [self.rod["tip_rest"] + y_rod, -w / 2],
                      [self.rod["tip_rest"] + y_rod, w / 2], [r0, w / 2]])
        ax.add_patch(Polygon(rot(P, turret_deg), fc=C_WRITER, ec="k", lw=0.6))
        ax.add_patch(Circle((0, 0), self.rod["tip_rest"], fill=False, ec=C_WRITER, ls=":", lw=0.6))
        ax.annotate("押し棒の先の通り道 r=12", polar(12.5, 200), fontsize=6, color=C_WRITER)
        ax.annotate("カム（ワンウェイB内蔵）", (0, -14), fontsize=7, ha="center", color=C_WRITER)

    # ------------------------------------------------------------ side sections
    def axial_stack(self):
        fa = self.cfg["forearm"]
        z = 0.0
        out = []
        for item in fa["axial"]:
            out.append(dict(item, z0=z, z1=z + item["length"]))
            z += item["length"] + fa["gap_between_layers"]
        return out

    def draw_side(self, ax, plane_deg: float):
        """Section through the axis, in the plane at plane_deg / plane_deg + 180."""
        st = self.axial_stack()
        Z = st[-1]["z1"]
        ax.set_xlim(-5, Z + 5); ax.set_ylim(-42, 42); ax.set_aspect("equal")
        ax.add_patch(Rectangle((0, self.R_in), Z, self.R_out - self.R_in, fc="#d9d9d9", ec=C_WALL, lw=0.6))
        ax.add_patch(Rectangle((0, -self.R_out), Z, self.R_out - self.R_in, fc="#d9d9d9", ec=C_WALL, lw=0.6))
        get = {s["name"][:2]: s for s in st}
        names = [s["name"] for s in st]
        S = {k: st[i] for i, k in enumerate(["pm", "gh", "red", "wm", "g12", "f1", "ring", "f2", "drum"])}
        rc = self.mod["center_radius"]
        box = lambda s, r0, r1, col, a=0.5, sign=1: ax.add_patch(
            Rectangle((s["z0"], sign * r0 if sign > 0 else -r1), s["z1"] - s["z0"], r1 - r0, fc=col, alpha=a, ec="k", lw=0.4))
        # common: motors, center shaft, turret
        pmr = self.cfg["parts"]["power_motor"]["body_diameter_mm"] / 2
        ax.add_patch(Rectangle((S["pm"]["z0"], -pmr), S["pm"]["length"], 2 * pmr, fc=C_POWER, alpha=0.5, ec="k", lw=0.5))
        ax.add_patch(Rectangle((S["gh"]["z0"], -18), S["gh"]["length"], 36, fc=C_POWER, alpha=0.35, ec="k", lw=0.4))
        tr = self.cfg["drive"]["transfer"]
        r_cen = tr["module"] * tr["z_center"] / 2
        ax.add_patch(Rectangle((S["red"]["z0"], -r_cen), 5, 2 * r_cen, fc=C_POWER, alpha=0.25, ec="k", lw=0.4))
        ax.add_patch(Rectangle((S["wm"]["z0"], -6), S["wm"]["length"], 12, fc=C_WRITER, alpha=0.5, ec="k", lw=0.5))
        ax.add_patch(Rectangle((S["g12"]["z0"] - 2, -self.r_shaft), S["f2"]["z1"] - S["g12"]["z0"] - 6,
                               2 * self.r_shaft, fc="k"))
        tc = self.turret
        z_star = S["f1"]["z0"] + 4
        ax.add_patch(Rectangle((z_star, tc["cup_inner"]), S["f2"]["z0"] + 16 - z_star, tc["cup_outer"] - tc["cup_inner"], fc=C_WRITER, alpha=0.4))
        ax.add_patch(Rectangle((z_star, -tc["cup_outer"]), S["f2"]["z0"] + 16 - z_star, tc["cup_outer"] - tc["cup_inner"], fc=C_WRITER, alpha=0.4))
        # ring gear (always at +-r_ring)
        rr = self.ring_radii()
        for sgn in (1, -1):
            r0, r1 = rr["tip_in"], rr["root"] + self.mod["ring_gear"]["rim"]
            ax.add_patch(Rectangle((S["ring"]["z0"], r0 if sgn > 0 else -r1), S["ring"]["length"], r1 - r0, fc=C_POWER, alpha=0.6, ec="k", lw=0.4))
        if plane_deg % 90 == 0:
            title = f"側面の断面（{plane_deg}°–{plane_deg + 180}°）：モジュール、ラッチ、押し棒、ドラム"
            for sgn in (1, -1):
                c = sgn * rc
                ax.add_patch(Rectangle((S["ring"]["z0"], c - self.rings["r_small"]), S["ring"]["length"], 2 * self.rings["r_small"], fc=C_POWER, alpha=0.8, ec="k", lw=0.4))
                ax.add_patch(Rectangle((S["f2"]["z0"], c - 10), S["f2"]["length"], 20, fc=C_MODULE, alpha=0.4, ec="k", lw=0.5))
                ax.add_patch(Rectangle((S["drum"]["z0"], c - 6), 12, 12, fc=C_MODULE, alpha=0.7, ec="k", lw=0.5))
            zl = S["f2"]["z0"] + 14
            ax.add_patch(Rectangle((zl - 2, self.cam.r_base), 4, self.rod["tip_rest"] - self.cam.r_base, fc=C_WRITER))
            ax.add_patch(Rectangle((zl - 1.5, -(self.cam.r_base + self.lift_prop)), 3, 2 * (self.cam.r_base + self.lift_prop), fc=C_WRITER, alpha=0.6))
            ax.add_patch(Rectangle((zl - 2, self.mod["latch"]["button_off"]), 4, 3, fc=C_MODULE, ec="k", lw=0.4))
            ax.annotate("押し棒", (zl + 3, 9), fontsize=6, color=C_WRITER)
            ax.annotate("ボタン", (zl + 3, 14), fontsize=6)
            ax.annotate("ドグクラッチ\nラッチ\nベルクランク", (S["f2"]["z0"] + 2, rc + 4), fontsize=6)
            ax.annotate("ドラム", (S["drum"]["z0"], rc + 7), fontsize=6)
        else:
            title = f"側面の断面（{plane_deg}°–{plane_deg + 180}°）：書き込みの歯車列、ゼネバ、動力の中間軸"
            G = self.gen
            # G2 + drive shaft at +C (driver side), layshaft at -26
            r2 = self.g12["module"] * self.g12["teeth"] / 2
            ax.add_patch(Rectangle((S["g12"]["z0"], G.C - r2), 6, 2 * r2, fc=C_WRITER, alpha=0.5, ec="k", lw=0.4))
            ax.add_patch(Rectangle((S["g12"]["z0"], -r2), 6, 2 * r2, fc=C_WRITER, alpha=0.3, ec="k", lw=0.4))
            ax.add_patch(Rectangle((S["g12"]["z0"] + 6.5, G.C - 8), 4, 16, fc=C_WRITER, alpha=0.3, ec="k", lw=0.4))
            ax.add_patch(Rectangle((S["g12"]["z0"], G.C - 1.5), S["f1"]["z1"] - S["g12"]["z0"], 3, fc="k"))
            ax.add_patch(Rectangle((S["f1"]["z0"], G.C - self.crank_boss(self.pin_hole)), 3, self.crank_boss(self.pin_hole) * 2, fc=C_WRITER, alpha=0.4, ec="k", lw=0.4))
            ax.add_patch(Rectangle((S["f1"]["z0"] + 3.5, -G.b), 4, 2 * G.b, fc=C_WRITER, alpha=0.6, ec="k", lw=0.4))
            ax.add_patch(Rectangle((S["red"]["z0"], -rc - self.r_layshaft), S["ring"]["z1"] - S["red"]["z0"], 2 * self.r_layshaft, fc=C_POWER))
            r_lay = tr["module"] * tr["z_layshaft"] / 2
            ax.add_patch(Rectangle((S["red"]["z0"], -rc - r_lay), 5, 2 * r_lay, fc=C_POWER, alpha=0.5, ec="k", lw=0.4))
            ax.add_patch(Rectangle((S["ring"]["z0"], -rc - self.rings["r_small"]), S["ring"]["length"], 2 * self.rings["r_small"], fc=C_POWER, alpha=0.8, ec="k", lw=0.4))
            ax.annotate("G1（ワンウェイA）", (S["g12"]["z0"], -r2 - 3), fontsize=6, color=C_WRITER)
            ax.annotate("G2・逆転止め", (S["g12"]["z0"], G.C + r2 + 1), fontsize=6, color=C_WRITER)
            ax.annotate("駆動車", (S["f1"]["z0"], G.C + self.crank_boss(self.pin_hole) + 1), fontsize=6, color=C_WRITER)
            ax.annotate("十字車", (S["f1"]["z0"] + 2, -G.b - 3), fontsize=6, color=C_WRITER)
            ax.annotate("中間軸 → ピニオン", (S["wm"]["z0"], -rc + 4), fontsize=6, color=C_POWER)
        for s in st:
            ax.axvline(s["z0"], color="#ccc", lw=0.4)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("肘からの距離 [mm]"); ax.set_ylabel("半径 [mm]")
        labels = ["動力M", "ギアヘッド", "受渡", "書込M", "G1G2", "面1", "リング", "面2", "ドラム"]
        for s, lab in zip(st, labels):
            ax.annotate(lab, ((s["z0"] + s["z1"]) / 2, 39), fontsize=6, ha="center")
