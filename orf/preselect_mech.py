"""Preselect / commit mechanism: exact geometry and kinematics (no CAD here).

One source for the shapes (cad/build_preselect.py builds the solids from the paths
below) and for the motion (the same functions place every part in every frame), so the
picture cannot drift away from the mechanism. Values: config/writer.yaml (preselect),
config/module.yaml, config/forearm.yaml.

Frames
  world   z along the forearm (+ toward the wrist), z = 0 at the push-rod plane (face 2),
          x toward module 0. Angles in degrees, + = counter-clockwise seen from the wrist.
  station u along the station's radial line, v tangential (+ = ccw), for the commit
          plungers at s_k = module angle + 45.
  module  origin on the module axis, x away from the forearm axis, y tangential (ccw),
          z as world. ON moves the fork / sleeve toward -z by the sleeve travel.

Chain (all exact, all driven by the writer motor angle):
  motor -> G1:G2 -> Geneva driver -> turret angle            (forward)
  motor -> cam (one-way B) -> push rod (flat face on the cam) (reverse)
  rod -> button (heart cam) -> preselect slider               (knock: stage)
  rod -> plunger -> pin in the ring's window -> ring angle    (commit)
  ring angle -> groove under each lock pin's peg -> pin radius -> fork free or held
"""
from __future__ import annotations

import copy
import math

import numpy as np

from orf import involute
from orf.drive import size_ring
from orf.geneva import Geneva
from orf.writer import Cam, LatchTrain


def rot(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class Mech:
    def __init__(self, c: dict):
        self.c = c
        ps = c["writer"]["preselect"]
        self.ps = ps
        self.angs = list(c["forearm"]["angles"]["modules"])
        self.n = len(self.angs)
        self.st_angs = [a + 180.0 / self.n for a in self.angs]           # commit stations
        self.Rm = c["module"]["center_radius"]
        self.lt = LatchTrain.from_config(c["module"])
        self.s_travel = self.lt.s_travel
        L = c["module"]["latch"]
        self.b_off, self.b_on, self.b_bot, self.b_need = L["button_off"], L["button_on"], L["bottom"], L["needed"]
        pp, rg = ps["plunger"], ps["ring"]
        self.pp, self.rg = pp, rg
        self.p_rest, self.p_need, self.p_bot = pp["rest"], pp["needed"], pp["bottom"]
        self.d_max = self.p_bot - self.p_rest
        self.g = pp["ring_deg_per_mm"]
        self.pin_uv = np.array([pp["pin"]["u"], pp["pin"]["v"]])
        self.pin_r = pp["pin"]["diameter"] / 2
        self.drop_max = rg["drop"]
        self.drop_deg = rg["drop_deg"]
        self.R_lock = rg["groove"]["r_locked"]
        mp = ps["module_parts"]
        self.mp = mp
        self.face_r = self.Rm + mp["fork_pad"]["x"][0]                    # fork face toward the forearm axis (world radius)
        self.notch = ps["fork_notch"]
        lp = ps["lock_pin"]
        self.lp = lp
        self.pin_in = self.R_lock - lp["peg"]["from_inner_end"]          # lock pin inner end, locked
        self.pin_tip = self.face_r + self.notch["depth"]                  # lock pin tip, locked (bottom of the notch)
        # writer
        wr = c["writer"]
        g = copy.deepcopy(wr["geneva"])
        g.update(ps["geneva"])
        self.gen = Geneva.from_config(g)
        self.g12 = ps["gears_G1G2"]["teeth_G1"] / ps["gears_G1G2"]["teeth_G2"]
        self.cam = Cam.from_config(wr["cam"], lift=wr["cam"].get("lift_proposed", wr["cam"]["lift"]))
        self.rod = wr["push_rod"]
        self.tip_rest = self.rod["tip_rest"]
        self.r_base = self.cam.r_base
        self.rod_w = self.rod["width"]
        self._cam_poly()
        self._train(c)

    # ------------------------------------------------------------ power path and output (module CAD)
    def _train(self, c):
        """Ring gear -> input gears (and the power pinion), and after the clutch the output
        shaft -> planetary N2 (fixed ring, carrier out) -> drum. Phases that make every pair
        mesh; angles in radians."""
        mod = c["module"]
        self.ct = ct = mod["cad_train"]
        rg = mod["ring_gear"]
        rs = next(s for s in size_ring([rg["module"]], mod["center_radius"], rg["pitch_radius_target"],
                                       mod["pinion_and_input"]["pitch_radius_target"]) if s["ok"])
        self.m_ring, self.z_ring, self.z_in = rs["m"], rs["z_ring"], rs["z_small"]
        self.alpha = rg["pressure_angle_deg"]
        self.pin_ang = c["forearm"]["angles"]["pinion"]
        pg = ct["planetary"]
        self.N2 = mod["drum"]["post_reduction"]
        assert abs(1 + pg["z_ring"] / pg["z_sun"] - self.N2) < 1e-9, "planetary teeth do not give drum.post_reduction"
        assert pg["z_ring"] == pg["z_sun"] + 2 * pg["z_planet"] and (pg["z_sun"] + pg["z_ring"]) % pg["n"] == 0
        self.pg = pg
        self.r_drum = mod["drum"]["radius"]
        self.a_pl = pg["m"] * (pg["z_sun"] + pg["z_planet"]) / 2          # sun-planet centre distance
        # input gears and pinion against the ring at ring angle 0 (their tooth angle when the input is at 0)
        self.c_in = [involute.phase_external_in_ring(self.z_ring, 0.0, self.z_in, math.radians(a)) for a in self.angs]
        self.c_pin = involute.phase_external_in_ring(self.z_ring, 0.0, self.z_in, math.radians(self.pin_ang))
        # planets at sun angle 0, and the fixed ring's tooth angle (module frame)
        self.b0 = [involute.phase_external_pair(pg["z_sun"], 0.0, pg["z_planet"], 2 * math.pi * k / pg["n"]) for k in range(pg["n"])]
        g = [involute.phase_internal(pg["z_planet"], self.b0[k], pg["z_ring"], 2 * math.pi * k / pg["n"]) for k in range(pg["n"])]
        pr = 2 * math.pi / pg["z_ring"]
        assert all(abs(involute.frac((x - g[0]) / pr + 0.5) - 0.5) < 1e-9 for x in g), "planets cannot all mesh"
        self.g0 = g[0]

    def ring_gear_deg(self, in_deg):
        return in_deg * self.z_in / self.z_ring                           # internal mesh: same direction

    def planetary(self, out_deg):
        """Module-frame angles [deg] for an output-shaft angle: carrier (= drum), and per planet
        its centre direction and its own tooth angle."""
        pg = self.pg
        q_s = math.radians(out_deg)
        cr = q_s / self.N2
        pl = []
        for k in range(pg["n"]):
            phi = cr + 2 * math.pi * k / pg["n"]
            q = self.b0[k] + cr - pg["z_sun"] / pg["z_planet"] * (q_s - cr)
            pl.append((math.degrees(phi), math.degrees(q)))
        return math.degrees(cr), pl

    def tendon_paths(self, m_arc=48):
        """The two strands of the tendon loop in the module frame (mm), each from where it starts
        on the drum to the wrist, and the sign of its motion for a positive drum turn
        (+1: paid out toward the wrist)."""
        ct = self.ct
        dr, pu, td = ct["drum"], ct["pulley"], ct["tendon"]
        R, w = self.r_drum, math.radians(dr["wrap_deg"])
        out = []
        for sgn, z in ((1, dr["strand_z"][0]), (-1, dr["strand_z"][1])):
            x = sgn * pu["x"]
            a0 = 0.0 if sgn > 0 else math.pi
            arc = [(R * math.cos(a0 - sgn * w * (1 - t)), R * math.sin(a0 - sgn * w * (1 - t)), z) for t in np.linspace(0, 1, m_arc)]
            yc, zc = pu["y"], z + pu["r"]
            bend = [(x, yc + pu["r"] * math.sin(b), zc - pu["r"] * math.cos(b)) for b in np.linspace(0, math.pi / 2, 12)]
            path = arc + [(x, 0.0, z)] + bend + [(x, yc + pu["r"], td["end_z"])]
            out.append(dict(pts=[[round(v, 4) for v in p] for p in path], sign=sgn))
        return out

    # ------------------------------------------------------------ writer: cam and Geneva
    def _cam_poly(self, m: int = 1440):
        """Cam outline in its own frame: r(phi) = base + lift law (phi from the rest point)."""
        phi = np.linspace(0, 2 * math.pi, m, endpoint=False)
        r = self.r_base + self.cam.y(phi)
        self.cam_xy = np.stack([r * np.cos(phi), r * np.sin(phi)], 1)

    def rod_lift(self, cam_rel: float) -> float:
        """Exact rise of the flat rod face over the cam (support function over the rod's
        width), in the rod's direction. The cam point under the rod is at cam angle cam_rel."""
        R = rot(-math.degrees(cam_rel))                   # cam frame -> rod frame (rod along +x)
        p = self.cam_xy @ R.T
        m = np.abs(p[:, 1]) <= self.rod_w / 2
        return float(np.max(p[m, 0])) - self.r_base

    def turret_deg(self, theta_d: float, theta0: float = math.pi) -> float:
        return math.degrees(float(self.gen.star_angle(theta_d)) - float(self.gen.star_angle(theta0)))

    # ------------------------------------------------------------ commit: plunger -> ring
    def theta(self, d: float) -> float:
        """Ring angle [deg] that plunger travel d [mm] gives (the window is cut for this law)."""
        return self.g * min(max(d, 0.0), self.d_max)

    def ring_angle(self, ds) -> float:
        return max(self.theta(d) for d in ds)

    def pin_world_station(self, d: float) -> np.ndarray:
        """Plunger pin centre in the station frame at travel d."""
        return self.pin_uv + np.array([d, 0.0])

    def window_path(self, m: int = 121, ext: float = 0.1) -> np.ndarray:
        """Pin centre in the ring's frame (station at angle 0) over the stroke."""
        ds = np.linspace(-ext, self.d_max + ext, m)
        return np.array([rot(-self.g * d) @ self.pin_world_station(d) for d in ds]), ds

    # ------------------------------------------------------------ ring -> lock pins
    def drop(self, th: float) -> float:
        a, b = self.drop_deg
        return self.drop_max * min(max((th - a) / (b - a), 0.0), 1.0)

    def groove_path(self, m: int = 161) -> np.ndarray:
        """Peg centre in the ring's frame for the module at angle 0, over every ring angle
        the ring can take (0 .. theta(d_max), a little beyond at both ends)."""
        ths = np.linspace(-0.4, self.theta(self.d_max) + 0.4, m)
        return np.array([rot(-t) @ np.array([self.R_lock - self.drop(t), 0.0]) for t in ths]), ths

    def lock_tip(self, th: float) -> float:
        return self.pin_tip - self.drop(th)

    def engagement(self, th: float) -> float:
        """How deep the lock pin is in the fork's notch [mm] (< 0: clear of the fork)."""
        return self.lock_tip(th) - self.face_r

    def fork_free(self, th: float) -> bool:
        return self.engagement(th) < -0.05

    # ------------------------------------------------------------ latch -> preselect slider
    def slider_off(self, b: float) -> float:
        """Slider offset [mm] (ON = -s_travel) for a button tip at b. The spec's bell crank
        ratio; the travel past ON while knocking goes into the latch train's spring."""
        return -self.lt.ratio * (min(max(b, self.b_off), self.b_on) - self.b_off)

    # ------------------------------------------------------------ checks of the design numbers
    def design_checks(self) -> dict:
        """The numbers the design must keep, with the push-rod tip tolerance (writer.push_rod.tolerance):
        held short of the commit the ring stays on the flat (no torque, the pins stay in);
        at the bottom of the stroke every pin is clear of its fork; at rest fully in."""
        tol = self.rod.get("tolerance", 0.0)
        pre = self.p_need - self.ps["pre_press_margin"] - self.p_rest
        need = self.p_need - self.p_rest
        th_pre, th_need, th_bot = self.theta(pre), self.theta(need), self.theta(self.d_max)
        th_pre_hi, th_bot_lo = self.theta(pre + tol), self.theta(self.d_max - tol)
        a, b = self.drop_deg
        ramp_arc = math.radians(b - a) * (self.R_lock - self.drop_max / 2)
        gamma = math.degrees(math.atan2(self.drop_max, ramp_arc))      # groove slope against the ring's motion
        k1 = math.radians(self.g) * float(np.hypot(*self.pin_world_station(need)))
        out = dict(
            tolerance_mm=tol,
            pre_press_mm=pre, theta_pre_deg=th_pre, theta_pre_plus_tol_deg=th_pre_hi, ramp_starts_deg=a,
            engagement_at_pre_mm=self.engagement(th_pre_hi),
            needed_mm=need, theta_needed_deg=th_need, clearance_at_needed_mm=-self.engagement(th_need),
            bottom_mm=self.d_max, theta_bottom_deg=th_bot, clearance_at_bottom_minus_tol_mm=-self.engagement(th_bot_lo),
            groove_slope_deg=gamma, window_ratio=k1, window_angle_deg=math.degrees(math.atan(k1)))
        out["ok"] = bool(th_pre_hi <= a - 0.1 and -self.engagement(th_need) >= 0.15
                         and -self.engagement(th_bot_lo) >= 0.15
                         and abs(self.engagement(0.0) - self.notch["depth"]) < 1e-9)
        return out

    def pin_push(self, mu: float = 0.3) -> float:
        """Net radial force [N] on one lock pin from a fork whose preselect spring pushes it
        (+ = toward the ring, out of the notch). Drafted notch wall (angle delta), friction on
        the wall and in the module wall's hole that takes the axial load."""
        de = math.radians(self.notch.get("draft_deg", 0.0))
        pspr = self.ps["preselect_spring"]
        F_ps = pspr["F0"] + pspr["k"] * self.s_travel
        N = F_ps / (math.cos(de) - mu * math.sin(de))
        return N * (math.sin(de) - 2 * mu * math.cos(de))

    def commit_force(self, mu: float = 0.3, staged_differs: int = 4, m: int = 55) -> dict:
        """Quasi-static estimate of the plunger force over the commit stroke (all four forks
        to switch: the worst case). Each wedge (window, groove) loses to friction as
        tan(a) / tan(a + phi). Springs: ring return, plunger return."""
        phi = math.atan(mu)
        rs = self.pp["return_spring"]
        a, b = self.drop_deg
        rr = self.R_lock - self.drop_max / 2
        gam = math.atan2(self.drop_max, math.radians(b - a) * rr)
        eta2 = math.tan(gam) / math.tan(gam + phi)
        res = max(0.0, -self.pin_push(mu)) * staged_differs               # N, radial, resisting
        ds = np.linspace(0, self.d_max, m)
        F = []
        for d in ds:
            th = self.theta(d)
            T = self.rg["return_torque"]                                   # N m
            if a <= th <= b and self.engagement(th) > 0:
                dr_dth = self.drop_max / math.radians(b - a) * 1e-3        # m / rad
                T += res * dr_dth / eta2
            rho = float(np.hypot(*self.pin_world_station(d))) * 1e-3
            k1 = math.radians(self.g) * rho * 1e3                          # tangential mm per plunger mm
            al = math.atan(k1)
            eta1 = math.tan(al) / math.tan(al + phi)
            F.append(T / rho * k1 / eta1 + rs["F0"] + rs["k"] * d)
        F = np.array(F)
        # the same with a square notch (draft 0), for comparison
        self.notch["draft_deg"], keep = 0.0, self.notch.get("draft_deg", 0.0)
        sq = max(0.0, -self.pin_push(mu)) * staged_differs
        self.notch["draft_deg"] = keep
        Tsq = self.rg["return_torque"] + sq * self.drop_max / math.radians(b - a) * 1e-3 / eta2
        rho = float(np.hypot(*self.pin_world_station(1.5))) * 1e-3
        k1 = math.radians(self.g) * rho * 1e3
        al = math.atan(k1)
        F_sq = Tsq / rho * k1 / (math.tan(al) / math.tan(al + phi)) + rs["F0"] + rs["k"] * 1.5
        return dict(d=ds.tolist(), F=F.tolist(), F_max=float(F.max()), F_square_notch=float(F_sq),
                    pin_push_N=self.pin_push(mu), tip_spring=self.rod["tip_spring_force"],
                    eta_groove=eta2, mu=mu)


# ====================================================================== timeline
class FlatRodCam:
    """The cam as the flat-faced push rod sees it (Mech.rod_lift, exact, not tabulated): drop-in
    for Cam.y in the simulation, so that the replay and the CAD parts agree exactly."""

    def __init__(self, mech: "Mech"):
        self.base, self.mech, self._last = mech.cam, mech, (None, 0.0)

    def y(self, th):
        a = np.asarray(th, dtype=float)
        if a.ndim == 0 or a.size == 1:
            t = float(a.ravel()[0])
            if self._last[0] != t:
                self._last = (t, self.mech.rod_lift(t))
            return np.full(a.shape, self._last[1])
        return np.array([self.mech.rod_lift(float(t)) for t in a.ravel()]).reshape(a.shape)

    def __getattr__(self, k):
        return getattr(self.base, k)


class Timeline:
    """Drives the mechanism from writer-motor operations and records every part's state.

    Ops: ("wait", s), ("power", on), ("F", n) forward n stations, ("K",) knock the module
    the rod faces, ("CP",) reverse to just short of the commit and hold, ("CL",) finish
    the turn (the commit), ("C",) both. Speeds are slowed down for viewing (demo)."""

    def __init__(self, mech: Mech, fps: int = 30, t_station: float = 0.55, t_rev: float = 2.2,
                 fork_speed: float = 9.0, spin_rps: float = 0.5):
        self.M, self.fps, self.dt = mech, fps, 1.0 / fps
        self.t_station, self.t_rev = t_station, t_rev
        self.fork_speed, self.spin = fork_speed, spin_rps * 360.0
        n = mech.n
        self.theta_d = math.pi                          # driver at the middle of its dwell
        self.theta_d0 = math.pi
        self.cam_rel = 0.0
        self.power = True
        self.w_in = self.spin                           # input dog speed [deg/s]
        self.in_ang = 0.0
        self.in_target = None
        self.staged = [False, True, False, False]
        self.fork = [(-mech.s_travel if s else 0.0) for s in self.staged]
        self.sleeve_ang = [0.0] * n
        self.b = [mech.b_on if s else mech.b_off for s in self.staged]
        self.pressed = [False] * n
        self.t = 0.0
        self.frames = []
        self.text = ""
        self.errors = []
        self.n_commit = 0

    # ---- derived
    def turret(self):
        return self.M.turret_deg(self.theta_d, self.theta_d0)

    def facing(self):
        """('m', j) module, ('c', k) commit station, or None while the turret moves."""
        T = self.turret()
        k = T / 45.0
        if abs(k - round(k)) * 45 > 0.5:
            return None
        k = int(round(k)) % (2 * self.M.n)
        return ("m", k // 2) if k % 2 == 0 else ("c", k // 2)

    def _step(self):
        M = self.M
        dt = self.dt
        # input dogs (power)
        if self.power:
            self.w_in = min(self.spin, self.w_in + self.spin * dt / 0.3)
            self.in_ang += self.w_in * dt
        elif self.in_target is not None:
            left = self.in_target - self.in_ang
            step = min(left, max(20.0, self.w_in) * dt)
            self.w_in = max(20.0, self.w_in * (1 - dt / 0.35))
            self.in_ang += step
            if left - step <= 1e-9:
                self.in_ang = self.in_target
                self.in_target = None
                self.w_in = 0.0
        # rod
        e = M.rod_lift(self.cam_rel)
        body_tip = self.tip_rest_val() + e
        f = self.facing()
        stop = M.b_bot if f is not None else math.inf
        tip = min(body_tip, stop)
        # buttons (heart cam)
        for j in range(M.n):
            rest = M.b_on if self.staged[j] else M.b_off
            if f == ("m", j) and tip > rest:
                self.b[j] = tip
                if tip >= M.b_need:
                    self.pressed[j] = True
            else:
                if self.pressed[j]:                     # released: the heart cam toggles
                    self.staged[j] = not self.staged[j]
                    self.pressed[j] = False
                    rest = M.b_on if self.staged[j] else M.b_off
                self.b[j] = max(rest, tip) if f == ("m", j) else rest
        # plungers and ring
        ds = [0.0] * M.n
        if f is not None and f[0] == "c":
            ds[f[1]] = max(0.0, tip - M.p_rest)
        th = M.ring_angle(ds)
        free = M.fork_free(th)
        eng = M.engagement(th)
        if any(d >= M.p_need - M.p_rest - 1e-9 for d in ds) and not getattr(self, "_c_on", False):
            self._c_on = True
            self.n_commit += 1
        elif all(d < M.p_need - M.p_rest - 0.2 for d in ds):
            self._c_on = False
        # forks: free -> run to the slider's side
        sl = [M.slider_off(self.b[j]) for j in range(M.n)]
        for j in range(M.n):
            target = -M.s_travel if self.staged[j] else 0.0
            if free:
                dz = target - self.fork[j]
                self.fork[j] += math.copysign(min(abs(dz), self.fork_speed * dt), dz)
            elif eng > 0:
                fj = self.fork[j]
                if min(abs(fj), abs(fj + M.s_travel)) > 0.05:
                    self.errors.append((round(self.t, 3), j, "lock pin came up while the fork was between notches"))
            if abs(self.fork[j] + M.s_travel) < 1e-6:
                if self.power or self.in_target is not None:
                    self.sleeve_ang[j] = self.in_ang
                else:
                    self.sleeve_ang[j] = self.in_ang
        st = dict(t=self.t, tur=self.turret(), theta_d=self.theta_d, cam_rel=self.cam_rel,
                  body_tip=body_tip, tip=tip, facing=f, b=list(self.b), d=ds, th=th, eng=eng, free=free,
                  slider=sl, fork=list(self.fork), staged=list(self.staged),
                  active=[abs(x + M.s_travel) < 1e-6 for x in self.fork],
                  in_ang=[self.in_ang] * M.n, out_ang=list(self.sleeve_ang), rho=[0.0] * M.n, sleeve=list(self.fork),
                  power=self.power, text=self.text,
                  n_commit=self.n_commit)
        self.frames.append(st)
        self.t += dt

    def tip_rest_val(self):
        return self.M.tip_rest

    # ---- ops
    def run(self, ops):
        M = self.M
        for op in ops:
            k = op[0]
            if k == "text":
                self.text = op[1]
            elif k == "wait":
                for _ in range(int(round(op[1] * self.fps))):
                    self._step()
            elif k == "power":
                self.power = op[1]
                if not op[1]:                            # stop the input dogs on a pin pitch (30 deg)
                    self.in_target = (math.floor(self.in_ang / 30.0) + 2) * 30.0
                else:
                    self.in_target = None
            elif k == "F":
                n_fr = int(round(op[1] * self.t_station * self.fps))
                d_th = 2 * math.pi * op[1] / n_fr
                for _ in range(n_fr):
                    self.theta_d += d_th
                    self._step()
            elif k in ("K", "CP", "CL", "C"):
                cm = M.cam
                if k == "CP":
                    need = M.p_need - M.ps["pre_press_margin"]
                    th = np.linspace(0, cm.dwell + cm.rise, 4000)
                    lift = np.array([M.rod_lift(x) for x in th[::20]])
                    i = int(np.argmax(M.tip_rest + lift >= need))
                    end = float(th[::20][i])
                else:
                    end = 2 * math.pi
                n_fr = max(1, int(round((end - self.cam_rel) / (2 * math.pi) * self.t_rev * self.fps)))
                da = (end - self.cam_rel) / n_fr
                for _ in range(n_fr):
                    self.cam_rel += da
                    self._step()
                if end >= 2 * math.pi - 1e-9:
                    self.cam_rel = 0.0
            else:
                raise ValueError(op)
        return self.frames


DEMO = [
    ("text", "指が動いている（MCP が ON）。書き込みモーターは止まっている"), ("wait", 1.0),
    ("text", "予約：ABD のボタンをノック。予約スライダだけが動き、予約ばねが縮む（フォークはロックピンが止めている）"), ("K",), ("wait", 0.6),
    ("text", "正転：ターレットを MCP へ"), ("F", 2),
    ("text", "予約：MCP をノック（OFF の予約）。MCP はまだ動き続けている"), ("K",), ("wait", 0.6),
    ("text", "正転：反映の位置（MCP と PIP の間）へ"), ("F", 1),
    ("text", "逆転：反映の手前まで押して待つ（リングは少し回るが、ロックピンはまだフォークの溝の中）"), ("CP",), ("wait", 1.2),
    ("text", "動作が終わり、動力が止まる"), ("power", False), ("wait", 1.2),
    ("text", "反映：残りを押す → リングが回り、溝がロックピンを引き下げる → 全部のフォークが一度に予約の側へ"), ("CL",),
    ("text", "ロックし直した。次の動作へ（ABD が ON、MCP が OFF）"), ("power", True), ("wait", 1.5),
    ("text", "正転：ターレットを PIP へ"), ("F", 1),
    ("text", "予約：PIP をノック（ON の予約）"), ("K",), ("wait", 0.4),
    ("text", "正転：反映の位置（PIP と DIP の間）へ"), ("F", 1),
    ("text", "逆転：反映の手前まで押して待つ"), ("CP",), ("wait", 0.8),
    ("text", "動力が止まる"), ("power", False), ("wait", 1.0),
    ("text", "反映：PIP が ON になる"), ("CL",),
    ("text", "次の動作へ"), ("power", True), ("wait", 1.5),
]


# ====================================================================== placing the parts
# Shared by the parts page (cad/build_preselect.py), the simulation replay (viz/record_web.py)
# and the check. A pose (x, y, z, rz) places a part's mesh: world = T(x, y, z) . Rz(rz) . local.
PINK, BLUE, GREY, ORANGE = [0.85, 0.2, 0.75], [0.15, 0.35, 0.9], [0.6, 0.62, 0.66], [0.95, 0.55, 0.15]
YELLOW, DARK, STEEL, FRAME = [0.95, 0.75, 0.1], [0.35, 0.36, 0.4], [0.75, 0.75, 0.78], [0.55, 0.58, 0.62]
TEAL, TEAL2 = [0.08, 0.55, 0.6], [0.3, 0.72, 0.74]                       # the output side: output shaft, planets, drum


def instance_list(M):
    """(name, part, index, colour, alpha, group) for every placed solid."""
    L = [("housing", "housing", 0, FRAME, 0.10, "fixed"), ("plate", "plate", 0, FRAME, 0.55, "fixed")]
    for j in range(M.n):
        L += [(f"case_{j}", "case", j, GREY, 0.22, "fixed"),
              (f"ingear_{j}", "input_gear", j, ORANGE, 1, "move"), (f"oshaft_{j}", "out_shaft", j, TEAL, 1, "move"),
              (f"pghouse_{j}", "pg_housing", j, GREY, 0.35, "fixed"), (f"drum_{j}", "drum", j, TEAL, 1, "move"),
              (f"bracket_{j}", "bracket", j, GREY, 0.45, "fixed"), (f"pulleys_{j}", "pulleys", j, [0.8, 0.8, 0.82], 1, "fixed"),
              (f"input_{j}", "input_disc", j, ORANGE, 1, "move"), (f"sleeve_{j}", "sleeve", j, DARK, 1, "move"),
              (f"shifter_{j}", "shifter", j, [0.5, 0.52, 0.58], 1, "move"),
              (f"fork_{j}", "fork", j, [0.42, 0.44, 0.5], 1, "move"), (f"slider_{j}", "slider", j, BLUE, 1, "move"),
              (f"spin_{j}", "slider_pin", j, STEEL, 1, "move"),
              (f"button_{j}", "button", j, [0.55, 0.57, 0.62], 1, "move"), (f"lockpin_{j}", "lock_pin", j, YELLOW, 1, "move")]
        L += [(f"planet_{j}_{p}", "planet", j, TEAL2, 1, "move") for p in range(M.pg["n"])]
    L += [("ringgear", "ring_gear", 0, ORANGE, 1, "move"), ("pinion", "pinion", 0, ORANGE, 1, "move")]
    for k in range(M.n):
        L += [(f"plunger_{k}", "plunger", k, PINK, 1, "move"), (f"ppin_{k}", "plunger_pin", k, STEEL, 1, "move")]
    L += [("ring", "ring", 0, PINK, 1, "move"), ("cup", "cup", 0, BLUE, 0.35, "move"), ("cam", "cam", 0, [0.25, 0.5, 1], 1, "move"),
          ("rod_body", "rod_body", 0, [0.05, 0.25, 0.85], 1, "move"), ("rod_cap", "rod_cap", 0, [0.05, 0.25, 0.85], 1, "move")]
    return L


JOINED = [("plunger_{k}", "ppin_{k}"), ("slider_{j}", "spin_{j}")]


def tendon_spec(M):
    """What the viewers need to draw the tendon strands (viz/web/train.js)."""
    td = M.ct["tendon"]
    return dict(paths=M.tendon_paths(), r=td["r"], bead_pitch=td["bead_pitch"], r_drum=M.r_drum,
                angs=list(M.angs), Rm=M.Rm, drums=[f"drum_{j}" for j in range(M.n)])


def _module_pose(M, j, dz=0.0, spin=0.0):
    a = M.angs[j]
    return [M.Rm * math.cos(math.radians(a)), M.Rm * math.sin(math.radians(a)), dz, a + spin]


def _radial_pose(a, u, z=0.0):
    return [u * math.cos(math.radians(a)), u * math.sin(math.radians(a)), z, a]


def poses(M, st):
    """Pose of every instance for one state. st keys: tur [deg], cam_rel [rad], body_tip, tip,
    b[j], d[k], th, fork[j] (mm, ON = -s_travel), sleeve[j] (mm, as fork), slider[j],
    in_ang[j], out_ang[j] [deg], rho[j] [deg] (input-dog phase)."""
    P = {"housing": [0, 0, 0, 0], "plate": [0, 0, 0, 0]}
    A = M.angs[0] + st["tur"]
    for j in range(M.n):
        P[f"case_{j}"] = _module_pose(M, j)
        q_in = st["in_ang"][j]
        P[f"ingear_{j}"] = [*_module_pose(M, j)[:3], math.degrees(M.c_in[j]) + q_in]       # world tooth angle
        P[f"oshaft_{j}"] = _module_pose(M, j, 0.0, st["out_ang"][j])
        cr, pl = M.planetary(st["out_ang"][j])
        P[f"drum_{j}"] = _module_pose(M, j, 0.0, cr)
        P[f"pghouse_{j}"] = _module_pose(M, j, 0.0, math.degrees(M.g0))
        P[f"bracket_{j}"] = _module_pose(M, j)
        P[f"pulleys_{j}"] = _module_pose(M, j)
        a = M.angs[j]
        for p, (phi, q) in enumerate(pl):
            x, y = M.a_pl * math.cos(math.radians(a + phi)), M.a_pl * math.sin(math.radians(a + phi))
            mp_ = _module_pose(M, j)
            P[f"planet_{j}_{p}"] = [mp_[0] + x, mp_[1] + y, 0.0, a + q]
        P[f"input_{j}"] = _module_pose(M, j, 0.0, st["in_ang"][j] + st["rho"][j])
        P[f"sleeve_{j}"] = _module_pose(M, j, st["sleeve"][j], st["out_ang"][j])
        P[f"shifter_{j}"] = _module_pose(M, j, st["sleeve"][j])
        P[f"fork_{j}"] = _module_pose(M, j, st["fork"][j])
        P[f"slider_{j}"] = _module_pose(M, j, st["slider"][j])
        P[f"spin_{j}"] = _module_pose(M, j, st["slider"][j])
        P[f"button_{j}"] = _radial_pose(M.angs[j], st["b"][j] - M.b_off)
        P[f"lockpin_{j}"] = _radial_pose(M.angs[j], -M.drop(st["th"]))
    for k in range(M.n):
        P[f"plunger_{k}"] = _radial_pose(M.st_angs[k], st["d"][k])
        P[f"ppin_{k}"] = _radial_pose(M.st_angs[k], st["d"][k])
    q0 = st["in_ang"][0]
    P["ringgear"] = [0, 0, 0, M.ring_gear_deg(q0)]
    pa = math.radians(M.pin_ang)
    P["pinion"] = [M.Rm * math.cos(pa), M.Rm * math.sin(pa), 0, math.degrees(M.c_pin) + q0]
    P["ring"] = [0, 0, 0, st["th"]]
    P["cup"] = [0, 0, 0, A]
    P["cam"] = [0, 0, 0, A - math.degrees(st["cam_rel"])]
    P["rod_body"] = _radial_pose(A, st["body_tip"] - M.tip_rest)
    P["rod_cap"] = _radial_pose(A, st["tip"] - M.tip_rest)
    return P


def cage_z(M):
    """Preselect slider's spring cage (slider frame, OFF): lower wall (z0, z1), upper wall (z0, z1)."""
    mp, s, so = M.mp, M.s_travel, M.mp["spring_solid"]
    tb, t = mp["fork_tab"], mp["slider"]["wall"]["t"]
    lo1 = tb["z"][0] - s - so
    hi0 = tb["z"][1] + s + so
    return (lo1 - t, lo1), (hi0, hi0 + t)


def springs(M, st):
    """End points and radius of the springs (drawn as coils, not solids)."""
    out = []
    mp = M.mp
    tb = mp["fork_tab"]
    (_, lo1), (hi0, _) = cage_z(M)
    xs, ys = sum(tb["x"]) / 2, 2.15
    rl, sh = mp["fork_rail"], mp["shifter"]
    am = math.radians(sum(sh["stem_deg"]) / 2)
    rr = sum(rl["r"]) / 2
    for j in range(M.n):
        a = math.radians(M.angs[j])
        ca, sa = math.cos(a), math.sin(a)
        cx, cy = M.Rm * ca, M.Rm * sa
        X, Y = cx + xs * ca - ys * sa, cy + xs * sa + ys * ca
        fz, sz, vz = st["fork"][j], st["slider"][j], st["sleeve"][j]
        out.append([X, Y, lo1 + sz, X, Y, tb["z"][0] + fz, 0.4])          # preselect springs
        out.append([X, Y, tb["z"][1] + fz, X, Y, hi0 + sz, 0.4])
        lx, ly = rr * math.cos(am), rr * math.sin(am)                       # fork springs (shifter <-> fork)
        X2, Y2 = cx + lx * ca - ly * sa, cy + lx * sa + ly * ca
        z0, z1 = _sleeve_mid(M), _sleeve_mid(M)
        out.append([X2, Y2, z0 - rl["window_half"] + fz, X2, Y2, z0 - sh["half"] + vz, 0.35])
        out.append([X2, Y2, z1 + sh["half"] + vz, X2, Y2, z1 + rl["window_half"] + fz, 0.35])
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


def _sleeve_mid(M):
    zi, zc = M.mp["input_disc"]["z"][1], M.mp["case_disc"]["z"][0]
    return 0.5 * ((zc - (zc - zi - M.s_travel)) + zc)


def state_from_sim(M, pm: dict) -> dict:
    """The same state dict from the simulation's record (RevolverSim frame info 'pm')."""
    tip_body = M.tip_rest + M.rod_lift(pm["cam"])
    st = pm["st"]
    facing = None if st < 0 else (("m", st // 2) if st % 2 == 0 else ("c", st // 2))
    tip = min(tip_body, M.b_bot) if facing is not None else tip_body
    d = [0.0] * M.n
    if facing is not None and facing[0] == "c":
        d[facing[1]] = min(max(0.0, tip - M.p_rest), M.d_max)
    th = M.ring_angle(d)
    return dict(tur=pm["tur"], cam_rel=pm["cam"], body_tip=tip_body, tip=tip, b=pm["xb"], d=d, th=th,
                fork=[-M.s_travel if x else 0.0 for x in pm["latch"]], sleeve=[-x for x in pm["sleeve"]],
                slider=[M.slider_off(b) for b in pm["xb"]], in_ang=pm["inp"], out_ang=pm["out"], rho=pm["rho"],
                staged=pm["staged"], eng=M.engagement(th), free=M.fork_free(th))
