"""Run the stage-A model (spec 5.2, 6): power motor with a speed loop, writer
(Geneva + cam + heart-cam latch) by rules, dog clutches by tooth position,
and the controllers of spec 6.1-6.3 (write planning, move to posture,
reciprocation).

Dog clutch (per module): the fork wants the sleeve at s_fork (mm from the
case end) = bell-crank ratio * (button - OFF position). The sleeve is in the
case dogs for s <= h, in the input dogs for s >= g, free in between
(break-before-make). It drops in only when the teeth line up within the
capture window (backlash + chamfers); otherwise it waits at the tips while the
free side turns (gravity on the finger, or the motor), as in checkpoint 1 (5).
With check_load, a loaded sleeve does not slide out (dog friction > fork spring).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import mujoco

from .finger_paths import polyline
import numpy as np

from .mjcf import build
from .params import load_config
from .writer import LatchTrain, plan
from .writer_speed import analyse as analyse_writer


@dataclass
class Frame:
    t: float
    xpos: np.ndarray
    xquat: np.ndarray
    tendons: list
    info: dict


def wrap(x, p):
    return (x + p / 2) % p - p / 2


class RevolverSim:
    def __init__(self, cfg=None, record_fps=None):
        self.cfg = cfg or load_config()
        # mechanism: "direct" (spec: the latch moves the fork) or "preselect" (the latch only
        # stages the state; one shared commit ring, turned by the writer at a turret station
        # between the modules, moves every fork to its staged side at once; writer.preselect)
        self.pre = self.cfg["sim"].get("writer", {}).get("mechanism", "direct") == "preselect"
        if self.pre:
            self.cfg = copy.deepcopy(self.cfg)
            self.cfg["writer"]["geneva"].update(self.cfg["writer"]["preselect"]["geneva"])
            self.cfg["writer"]["gears_G1G2"].update(self.cfg["writer"]["preselect"].get("gears_G1G2", {}))
        c = self.cfg
        self.xml, self.meta = build(c)
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(self.m)
        m, meta = self.m, self.meta
        self.n = meta["n"]
        self.names = meta["names"]
        self.mot = meta["motor"]
        self.dt = m.opt.timestep
        sim = c["sim"]
        jid = lambda nm: m.joint(nm)
        self.qa = {nm: jid(nm).qposadr[0] for nm in [m.joint(i).name for i in range(m.njnt)]}
        self.va = {nm: jid(nm).dofadr[0] for nm in [m.joint(i).name for i in range(m.njnt)]}
        self.eq_on = [m.equality(f"on_{j}").id for j in range(self.n)]
        self.eq_off = [m.equality(f"off_{j}").id for j in range(self.n)]
        # power: speed loop on the ring
        self.G_mr, self.G_ri, self.N2 = meta["G_mr"], meta["G_ri"], meta["N2"]
        r_d, r_j = meta["r_drum"], meta["r_joint"]
        self.drum_per_joint = r_j / r_d
        self.out_per_joint = self.drum_per_joint * meta["N2"]
        self.ring_per_drum = self.N2 / self.G_ri
        pw = sim["power"]
        self.w_nom = math.radians(pw["joint_speed_deg_s"]) * self.drum_per_joint * self.ring_per_drum
        self.alpha = pw["drum_accel"] * self.ring_per_drum
        bw = pw["speed_bandwidth"]
        self.kp = meta["J_ring"] * bw / meta["gain"]
        self.ki = self.kp * bw / 4
        self.kpos = pw.get("position_gain", bw / 4)          # outer loop: ring follows the integral of w_ref
        self.lag = pw.get("stop_lag_s", 0.0)                # extra lag used to predict the stop
        self.approach_deg = pw.get("approach_deg", 3.0)     # run this far (joint deg) at the approach speed before a stop goal
        self.approach_speed = pw.get("approach_speed", 0.2) # ... to this fraction of the normal speed
        self.ring_ref = None
        self.ref_window = pw.get("ref_window_rad", 0.01)     # |ring_ref - ring| at most this [rad of the ring]
        self._sat = False
        self.I_lim = c["parts"]["power_driver"]["I_peak_allowed"]
        self.w_ref = self.w_target = self.integ = self.V = 0.0
        # writer
        ws = sim.get("writer", {})
        self.writer_ratio = ws.get("ratio", 298)
        row = analyse_writer(c, [self.writer_ratio])[0]
        self.w_fwd = 2 * math.pi / row["t_forward_s"]          # speed-torque line with the Geneva / knock load
        self.g12 = row["g12"]                                  # driver turns per motor turn (G1:G2)
        self.w_rev = 2 * math.pi / row["t_knock_s"]
        pl = ws.get("pipeline", {})
        self.index_ahead = pl.get("index_ahead", False)       # idea 1: turn the turret while the finger moves
        self.press_hold = pl.get("press_hold", False)         # idea 2: press, wait at the cam top, release on time
        self.stage_ahead = pl.get("stage_ahead", False)       # preselect: stage the next state while the finger moves
        self.off_on_fly = pl.get("off_on_the_fly", False)     # idea 3: OFF while the ring still turns (slowly)
        self.fly_speed = pl.get("fly_speed", 0.15)            # ring speed for the last part (fraction of normal)
        self.fly_slow_deg = pl.get("fly_slow_deg", 12.0)      # start slowing this far from the goal (joint deg)
        self.wq = []                                          # writer operations to do (run inside step())
        self.w_op = None
        self.w_wait = 0.0
        self.w_last = 0
        self.w_error = None
        self.armed = None                                     # module whose button is held pressed
        self.early_release = 0                                # idea 2: a held button released for the wrong joint
        self.fly_done = 0                                     # idea 3: OFFs done while the ring turned
        self.fly_fallback = 0                                 # idea 3: the writer was not ready, stopped instead
        self.max_case_hit = [0.0] * 4                         # peak tendon tension [N] just after the case dogs catch
        self.t_settle = c["writer"]["timing"]["settle_s"]
        self.t_reverse = c["writer"]["timing"]["reverse_s"]
        self.gen, self.cam = meta["geneva"], meta["cam"]
        if self.pre:                                          # the CAD's flat-faced rod (cad/build_preselect.py)
            from .preselect_mech import FlatRodCam, Mech
            self.mech = Mech(c)
            self.cam = FlatRodCam(self.mech)
        self.theta_d = math.pi                           # driver at the middle of its dwell
        self.psi0 = float(self.gen.star_angle(self.theta_d))
        self.S = self.gen.n                                   # turret stations
        self.spm = self.S // self.n                           # stations per module (2 with preselect: odd = commit)
        self.cam_rel = 0.0
        self.wm_angle = 0.0
        self.wdir = 0
        self.n_fwd = self.n_rev = 0
        self.writer_text = ""
        # latch / clutch
        self.lt = LatchTrain.from_config(c["module"])
        L = c["module"]["latch"]
        self.b_off, self.b_on, self.b_bot, self.b_need = L["button_off"], L["button_on"], L["bottom"], L["needed"]
        self.tip_rest = c["writer"]["push_rod"]["tip_rest"]
        cm = self.cam
        self.cam_press = cm.dwell + cm.rise + cm.top / 2       # middle of the top dwell: button held at the bottom
        # from the held press, the cam angle at which the sleeve reaches the case dogs (s_fork <= h)
        xb_h = self.b_off + c["module"]["dog_clutch"]["engage_depth"] / self.lt.ratio
        th = np.linspace(self.cam_press, 2 * math.pi, 4000)
        self.cam_case = float(th[np.argmax(self.tip_rest + cm.y(th) <= xb_h)])
        dc = c["module"]["dog_clutch"]
        self.h, self.g = dc["engage_depth"], dc["gap"]
        self.pitch = 2 * math.pi / dc["teeth"]
        self.cap = min(1.0, dc["backlash_fraction"] + 2 * dc["chamfer_fraction"])
        self.mu_r = dc["mu"] / (dc["mean_radius"] * 1e-3)
        self.teeth = sim["dog"]["teeth_model"]
        self.check_load = sim["dog"]["check_load"]
        rng = np.random.default_rng(sim["dog"]["seed"])
        self.rho0 = rng.uniform(0, self.pitch, self.n)   # input-side tooth phase of each module
        self.sig0 = np.zeros(self.n)                     # case-side phase (starts engaged)
        self.latch = [False] * self.n                    # fork side (ON = input dogs)
        self.staged = [False] * self.n                   # preselect: heart-cam state, applied at the next commit
        self.pressed = [False] * self.n
        ps = c["writer"].get("preselect", {})
        pp = ps.get("plunger", {})
        self.c_rest, self.c_need, self.c_bot = pp.get("rest", 13.5), pp.get("needed", 15.0), pp.get("bottom", 16.2)
        self.c_ring_k = math.radians(pp.get("ring_deg_per_mm", 5.0))   # the window shape makes this exact (orf/preselect_mech.py)
        th = np.linspace(0, self.cam_press, 4000)
        need = self.c_need - ps.get("pre_press_margin", 0.4)
        self.cam_precommit = float(th[np.argmax(self.tip_rest + cm.y(th) >= need)])
        self.c_armed = False                             # commit plunger held just short of the commit
        self.c_pressed = False
        self.cpl = 0.0                                   # plunger travel [mm]
        self.n_commit = 0
        self.early_commit = 0                            # a held commit fired for the wrong set
        self.xb = [self.b_off] * self.n
        self.mode = ["case"] * self.n
        self.sleeve = [0.0] * self.n
        self.stuck = [False] * self.n
        self.events = []
        # recording
        self.record_dt = 1 / (record_fps or sim["record_fps"])
        self.frames: list[Frame] = []
        self._next_rec = 0.0
        self.phase = ""
        self.tip_force = 0.0
        self._init_tendons()

    # ------------------------------------------------------------ setup
    def _init_tendons(self):
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        k, T0 = self.meta["k_tendon"], self.cfg["sim"]["tendon"]["pretension"]
        m.tendon_lengthspring[:, 0] = 0.0
        m.tendon_lengthspring[:, 1] = d.ten_length - T0 / k
        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------ helpers
    @property
    def t(self):
        return self.d.time

    def q(self, j=None):
        if j is None:
            return np.array([self.d.qpos[self.qa[nm]] for nm in self.names])
        return self.d.qpos[self.qa[self.names[j]]]

    def qd(self, j):
        return self.d.qvel[self.va[self.names[j]]]

    def J(self, key):
        return self.names.index(key) if isinstance(key, str) else key

    @property
    def turret(self):
        return float(self.gen.star_angle(self.theta_d)) - self.psi0

    def station(self):
        """Turret station the push rod faces (None while the turret moves). With 8 slots
        the even stations are modules and the odd ones commit stations."""
        step = 2 * math.pi / self.S
        k = self.turret / step
        return int(round(k)) % self.S if abs(k - round(k)) * step < 0.0314 else None

    def facing(self):
        """Module the push rod faces (None while the turret moves or faces a commit station)."""
        st = self.station()
        return None if st is None or st % self.spm else st // self.spm

    def _eq_force(self, eid):
        d = self.d
        rows = np.where((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eid))[0]
        return float(np.sum(d.efc_force[rows])) if len(rows) else 0.0

    # ------------------------------------------------------------ rules: latch and clutch
    def _latch_and_clutch(self):
        d, m = self.d, self.m
        k = self.facing()
        y = float(self.cam.y(np.array([self.cam_rel]))[0])
        tog = self.staged if self.pre else self.latch         # what a knock toggles
        if self.pre:                                          # commit plunger and ring
            st = self.station()
            xp = min(max(self.c_rest, self.tip_rest + y), self.c_bot) if st is not None and st % self.spm else self.c_rest
            self.cpl = xp - self.c_rest
            if xp >= self.c_need and not self.c_pressed:
                self.c_pressed = True
                self._commit()
            elif self.c_pressed and xp < self.c_need - 0.2:
                self.c_pressed = False
        for j in range(self.n):
            rest = self.b_on if tog[j] else self.b_off
            xb = rest
            if k == j:
                xb = min(max(rest, self.tip_rest + y), self.b_bot)
            if xb >= self.b_need:
                self.pressed[j] = True
            elif self.pressed[j] and xb < self.b_need - 0.2:
                self.pressed[j] = False
                tog[j] = not tog[j]                          # heart cam: the state changes on release
                self.events.append((self.t, j, ("予約" if self.pre else "") + ("ON" if tog[j] else "OFF")))
                rest = self.b_on if tog[j] else self.b_off
                xb = max(rest, xb) if k == j else rest
            self.xb[j] = xb
            if self.pre:                                     # the fork follows the committed side only
                s_fork = self.lt.ratio * ((self.b_on if self.latch[j] else self.b_off) - self.b_off)
            else:
                s_fork = self.lt.ratio * (xb - self.b_off)
            out = d.qpos[self.qa[f"out_{j}"]]
            inp = d.qpos[self.qa[f"inp_{j}"]]
            mode = self.mode[j]
            self.stuck[j] = False
            if mode == "in" and s_fork < self.g:
                F = self.lt.F0_fork + self.lt.k_fork * (self.lt.s_travel - s_fork)
                if self.check_load and self.mu_r * abs(self._eq_force(self.eq_on[j])) > F:
                    self.stuck[j] = True
                else:
                    d.eq_active[self.eq_on[j]] = 0
                    mode = "free"
            elif mode == "case" and s_fork > self.h:
                F = self.lt.F0_fork + self.lt.k_fork * s_fork
                if self.check_load and self.mu_r * abs(self._eq_force(self.eq_off[j])) > F:
                    self.stuck[j] = True
                else:
                    d.eq_active[self.eq_off[j]] = 0
                    mode = "free"
            if mode == "free":
                if s_fork >= self.g:
                    rel = out - inp
                    e = wrap(rel - self.rho0[j], self.pitch) if self.teeth else 0.0
                    if abs(e) <= self.cap * self.pitch / 2:
                        m.eq_data[self.eq_on[j], 0] = rel - e      # chamfers turn it onto the tooth gap
                        d.eq_active[self.eq_on[j]] = 1
                        mode = "in"
                elif s_fork <= self.h:
                    e = wrap(out - self.sig0[j], self.pitch) if self.teeth else 0.0
                    if abs(e) <= self.cap * self.pitch / 2:
                        m.eq_data[self.eq_off[j], 0] = out - e
                        d.eq_active[self.eq_off[j]] = 1
                        mode = "case"
                        self._hit = (j, self.t)
            self.mode[j] = mode
            if mode == "in":
                self.sleeve[j] = self.lt.s_travel if not self.stuck[j] else self.lt.s_travel
            elif mode == "case":
                self.sleeve[j] = min(max(s_fork, 0.0), self.h) if not self.stuck[j] else 0.0
            else:
                self.sleeve[j] = min(max(s_fork, self.h), self.g)

    def _commit(self):
        """The commit ring has turned: every fork goes to its staged side."""
        for j in range(self.n):
            if self.latch[j] != self.staged[j]:
                self.events.append((self.t, j, "ON" if self.staged[j] else "OFF"))
        self.latch = list(self.staged)
        self.n_commit += 1

    # ------------------------------------------------------------ kinematic parts
    def _kinematic(self):
        d = self.d
        qa, va = self.qa, self.va
        ring = d.qpos[qa["ring"]]
        lay = ring * self.G_ri                                   # pinion turns like the inputs
        tr = self.cfg["drive"]["transfer"]
        sets = {"lay": lay, "cgear": -lay * tr["z_layshaft"] / tr["z_center"],
                "wshaft": self.wm_angle, "g1": self.theta_d / self.g12, "drv": -self.theta_d,
                "turret": self.turret, "cam": self.turret - self.cam_rel}
        st = self.station()
        y = float(self.cam.y(np.array([self.cam_rel]))[0])
        tip = self.tip_rest + y
        if st is not None and tip > self.b_bot:
            y -= tip - self.b_bot                                # the tip spring takes the rest
        sets["rod"] = y * 1e-3
        if self.pre:
            sets["cring"] = self.c_ring_k * self.cpl
            for p in range(self.n):
                sets[f"cpl_{p}"] = (self.cpl if st is not None and st % self.spm and st // self.spm == p else 0.0) * 1e-3
        for j in range(self.n):
            sets[f"btn_{j}"] = (self.xb[j] - self.b_off) * 1e-3
            sets[f"bc_{j}"] = -(self.xb[j] - self.b_off) / 5.0
            sets[f"slv_{j}"] = (self.lt.s_travel - self.sleeve[j]) * 1e-3   # +x = toward the case dogs
        for nm, v in sets.items():
            d.qpos[qa[nm]] = v
            d.qvel[va[nm]] = 0.0

    # ------------------------------------------------------------ one step
    def step(self):
        d, mot = self.d, self.mot
        dw = self.alpha * self.dt
        w_prev = self.w_ref
        self.w_ref += max(-dw, min(dw, self.w_target - self.w_ref))
        a_ref = (self.w_ref - w_prev) / self.dt
        w = d.qvel[self.va["ring"]]
        wm = w * self.G_mr
        ring = d.qpos[self.qa["ring"]]
        if self.ring_ref is None:
            self.ring_ref = ring
        self.ring_ref += self.w_ref * self.dt
        # anti-windup: while the current limit holds the ring back the reference must not run
        # ahead (or the ring overshoots it when braking and is pulled back). Only then: at rest
        # the reference must stay put so that the loop holds the position against the tendons
        if self._sat:
            self.ring_ref = min(max(self.ring_ref, ring - self.ref_window), ring + self.ref_window)
        e = self.w_ref + self.kpos * (self.ring_ref - ring) - w
        V_ff = (mot.Ke * self.G_mr * self.w_ref + mot.R * mot.I0 * np.sign(self.w_ref)
                + self.meta["J_ring"] * a_ref / self.meta["gain"])          # inertia feedforward
        V = V_ff + self.kp * e + self.integ
        lo, hi = mot.Ke * wm - mot.R * self.I_lim, mot.Ke * wm + mot.R * self.I_lim
        Vc = float(np.clip(V, max(lo, -mot.V_nom), min(hi, mot.V_nom)))
        self._sat = V != Vc
        if V == Vc:
            self.integ += self.ki * e * self.dt
        self.V = Vc
        d.ctrl[0] = Vc
        if self.tip_force:
            self._apply_tip_force()
        self._writer_step()
        self._latch_and_clutch()
        h = getattr(self, "_hit", None)
        if h is not None and self.t - h[1] < 0.05:           # peak tendon tension just after the case dogs catch
            jj = h[0]
            k = self.meta["k_tendon"]
            T = max((self.d.ten_length[i] - self.m.tendon_lengthspring[i, 1]) * k for i in (2 * jj, 2 * jj + 1))
            self.max_case_hit[jj] = max(self.max_case_hit[jj], T)
        self._kinematic()
        mujoco.mj_step(self.m, d)
        self._kinematic()
        if d.time + 1e-12 >= self._next_rec:
            self._record()
            self._next_rec += self.record_dt

    def _apply_tip_force(self):
        m, d = self.m, self.d
        b = m.body("dist").id
        tip = d.site_xpos[m.site("tip").id]
        F = np.array([0.0, 0.0, -self.tip_force])
        d.xfrc_applied[b, :3] = F
        d.xfrc_applied[b, 3:] = np.cross(tip - d.xipos[b], F)

    def run_for(self, T):
        for _ in range(int(round(T / self.dt))):
            self.step()

    def current(self):
        wm = self.d.qvel[self.va["ring"]] * self.G_mr
        return (self.V - self.mot.Ke * wm) / self.mot.R

    def _record(self):
        m, d = self.m, self.d
        tens = []
        for i in range(m.ntendon):
            tens.append(polyline(m, d, i))                  # arcs on the pulleys and notch corners filled in
        k = self.meta["k_tendon"]
        T = [max(0.0, (d.ten_length[i] - m.tendon_lengthspring[i, 1]) * k) for i in range(m.ntendon)]
        wm = d.qvel[self.va["ring"]] * self.G_mr
        fk = self.facing()
        self.frames.append(Frame(d.time, d.xpos.copy(), d.xquat.copy(), tens, dict(
            rpm=wm * 60 / (2 * math.pi), V=self.V, I=self.current(), q=np.degrees(self.q()).tolist(), T=T,
            latch=[int(x) for x in self.latch], mode=[("stuck" if s else md) for md, s in zip(self.mode, self.stuck)],
            wdir=self.wdir, nf=self.n_fwd, nr=self.n_rev, tur=(-1 if fk is None else fk),
            st=[int(x) for x in self.staged] if self.pre else None, nc=self.n_commit,
            sta=(-1 if self.station() is None else self.station()),
            ph=self.phase, wr=self.writer_text, F=self.tip_force, pm=self._pm() if self.pre else None)))

    def _pm(self):
        """Preselect parts state for the CAD replay (orf.preselect_mech.state_from_sim)."""
        d, qa = self.d, self.qa
        st = self.station()
        # the sleeve as drawn: the frame the dogs are found engaged they may still be turned a little
        # (the chamfers turn them as the sleeve goes in), so it stays at the tooth tips until the
        # error is within the pins' clearance
        dc = self.cfg["module"]["dog_clutch"]
        tol = 0.05 / dc["mean_radius"]                     # pin clearance 0.05 mm (cad/build_preselect.py dog holes)
        slv = []
        for j in range(self.n):
            x = self.sleeve[j]
            if self.mode[j] == "in" and self.teeth:
                e = wrap(d.qpos[qa[f"out_{j}"]] - d.qpos[qa[f"inp_{j}"]] - self.rho0[j], self.pitch)
                if abs(e) > tol:
                    x = min(x, self.g)
            slv.append(x)
        return dict(tur=math.degrees(self.turret), cam=self.cam_rel, st=-1 if st is None else st,
                    xb=list(self.xb), latch=[bool(x) for x in self.latch], sleeve=slv,
                    inp=[math.degrees(d.qpos[qa[f"inp_{j}"]]) for j in range(self.n)],
                    out=[math.degrees(d.qpos[qa[f"out_{j}"]]) for j in range(self.n)],
                    rho=np.degrees(self.rho0).tolist(), staged=[bool(x) for x in self.staged])

    # ------------------------------------------------------------ power motor
    def stop_motor(self):
        self.w_target = 0.0
        while abs(self.w_ref) > 0 or abs(self.d.qvel[self.va["ring"]]) > 0.02:
            self.step()
        self.run_for(0.03)

    def out(self, j):
        return self.d.qpos[self.qa[f"out_{j}"]]

    def out_vel(self, j):
        return self.d.qvel[self.qa_v(f"out_{j}")]

    def qa_v(self, nm):
        return self.va[nm]

    def goal_out(self, j, deg):
        """Clutch-output angle at which to stop for joint angle `deg`: the case dogs
        only take the output at sig0 + k * pitch, so the goal is the nearest of these
        (the controller reads the output angle, i.e. a drum encoder)."""
        o = math.radians(deg) * self.out_per_joint
        if not self.teeth:
            return o
        return self.sig0[j] + self.pitch * round((o - self.sig0[j]) / self.pitch)

    def goal_deg(self, j, deg):
        return math.degrees(self.goal_out(j, deg) / self.out_per_joint)

    def _approach(self, direction, speed, dists_rad_out):
        """Ring speed command: come down to approach_speed before the nearest stop
        goal (braking distance from the present speed plus approach_deg of the
        joint), so the output stops inside the case dogs' capture window (the
        output turns N2 times faster than the drum)."""
        if not dists_rad_out:
            return direction * self.w_nom * speed
        w_out = abs(self.d.qvel[self.va["ring"]]) * self.G_ri
        w_app = self.w_nom * min(speed, self.approach_speed) * self.G_ri
        a_out = self.alpha * self.G_ri
        d_slow = max(0.0, w_out**2 - w_app**2) / (2 * a_out) + w_out * 0.01 \
            + math.radians(self.approach_deg) * self.out_per_joint
        near = min(dists_rad_out) <= d_slow
        return direction * self.w_nom * (min(speed, self.approach_speed) if near else speed)

    def run_until(self, direction, targets: dict, speed=1.0, t_max=4.0, approach=True):
        """Spin the ring until one of the ON joints in `targets` {joint: deg}
        reaches its goal (read on the clutch output; braking early by the predicted
        stopping distance: ramp-down plus the speed-loop lag).
        Returns the joints that reached their goal."""
        tg = {self.J(k): self.goal_out(self.J(k), v) for k, v in targets.items()}
        sg = {j: math.copysign(1.0, g - self.out(j)) for j, g in tg.items()}
        tg = {j: g for j, g in tg.items() if sg[j] == direction}     # the output turns with the ring
        if not tg:
            return []
        self.w_target = direction * self.w_nom * speed
        t0 = self.t
        hit = []
        while self.t - t0 < t_max and not hit:
            if approach:
                self.w_target = self._approach(direction, speed, [abs(g - self.out(j)) for j, g in tg.items()])
            w = abs(self.d.qvel[self.va["ring"]])
            for j, g in tg.items():
                v = self.out_vel(j) * sg[j]
                stop = v * (w / (2 * self.alpha) + self.lag) if v > 0 else 0.0
                if (g - self.out(j)) * sg[j] <= stop:
                    hit.append(j)
            self.step()
        self.stop_motor()
        return hit

    # ------------------------------------------------------------ writer
    # The writer runs inside step() from a queue, so it can work while the ring turns.
    # Operations: ("F",) one forward turn (turret to the next module); ("P", j) reverse
    # until the cam top (button of the facing module j pressed and held); ("L", j)
    # reverse to the end of the turn (button released: the heart cam toggles).
    # A knock is P then L.
    # Preselect: ("CP",) reverse until the commit plunger is just short of the commit (held);
    # ("CL",) on to the end of the turn (the ring commits on the way); ("C",) both at once.
    def set_pipeline(self, index_ahead=None, press_hold=None, off_on_the_fly=None, stage_ahead=None):
        """Switch the ways of overlapping writing and motion at run time (None: keep).
        Safe at any moment: a button held pressed is released by the next write()."""
        if index_ahead is not None:
            self.index_ahead = bool(index_ahead)
        if press_hold is not None:
            self.press_hold = bool(press_hold)
        if off_on_the_fly is not None:
            self.off_on_fly = bool(off_on_the_fly)
        if stage_ahead is not None:
            self.stage_ahead = bool(stage_ahead)
        return dict(index_ahead=self.index_ahead, press_hold=self.press_hold, off_on_the_fly=self.off_on_fly,
                    stage_ahead=self.stage_ahead)

    @property
    def writer_busy(self):
        return bool(self.wq) or self.w_op is not None or self.w_wait > 0

    def _writer_step(self):
        if self.w_wait > 0:
            self.w_wait -= self.dt
            return
        if self.w_op is None:
            if not self.wq:
                self.wdir = 0
                return
            op = self.wq.pop(0)
            dirn = +1 if op[0] == "F" else -1
            if self.w_last and dirn != self.w_last:
                self.w_last = dirn
                self.w_wait = self.t_reverse
                self.wq.insert(0, op)
                self.wdir = 0
                return
            self.w_last = dirn
            if op[0] == "F":
                left = 2 * math.pi / self.g12                   # motor angle for one index
                self.writer_text = "正転：ターレットを隣へ"
            elif op[0] == "P":
                left = self.cam_press - self.cam_rel
                self.writer_text = f"逆転：{self.names[op[1]]} のボタンを押して待つ"
            elif op[0] == "CP":
                left = self.cam_precommit - self.cam_rel
                self.writer_text = "逆転：反映の手前まで押して待つ"
            elif op[0] in ("CL", "C"):
                left = 2 * math.pi - self.cam_rel
                self.writer_text = "逆転：反映（予約を一斉にクラッチへ）"
                op = op + (self.n_commit,)
            else:
                tog = self.staged if self.pre else self.latch
                left = 2 * math.pi - self.cam_rel
                pre = "予約" if self.pre else ""
                self.writer_text = f"逆転：{self.names[op[1]]} のボタンを離す → {pre}{'OFF' if tog[op[1]] else 'ON'}"
                op = op + (tog[op[1]],)
            self.w_op = [op, max(left, 0.0)]
        op, left = self.w_op
        dirn = +1 if op[0] == "F" else -1
        self.wdir = dirn
        da = min((self.w_fwd if dirn > 0 else self.w_rev) * self.dt, left)
        self.w_op[1] -= da
        self.wm_angle += dirn * da
        if dirn > 0:
            self.theta_d += da * self.g12
        else:
            self.cam_rel += da
        if self.w_op[1] <= 1e-12:
            self.w_op = None
            if op[0] == "F":
                self.n_fwd += 1
                if not (self.wq and self.wq[0][0] == "F"):         # a run of forward turns is one motion
                    self.w_wait = self.t_settle
            elif op[0] == "P":
                self.armed = op[1]
            elif op[0] == "CP":
                self.c_armed = True
            elif op[0] in ("CL", "C"):
                self.cam_rel = 0.0
                self.c_armed = False
                self.w_wait = self.t_settle
                if self.n_commit == op[1]:
                    self.w_error = "commit turn did not turn the commit ring"
            else:
                self.n_rev += 1
                self.cam_rel = 0.0
                self.armed = None
                self.w_wait = self.t_settle
                if (self.staged if self.pre else self.latch)[op[1]] == op[2]:
                    self.w_error = f"knock on {self.names[op[1]]} did not switch the latch"
            if not self.wq:
                self.writer_text = ""

    def wait_writer(self):
        while self.writer_busy:
            self.step()
        if self.w_error:
            raise RuntimeError(self.w_error)

    def queue_index_to(self, j):
        """Forward turns until the push rod faces module j (needs the cam at rest)."""
        k = self.facing()
        if k is None:
            raise RuntimeError("turret not at an index position")
        self.wq += [("F",)] * ((j - k) % self.n)

    def queue_plan(self, on: set):
        """Spec 6.1 plan as writer operations (forward turns, knocks)."""
        target = tuple(int(j in on) for j in range(self.n))
        state = tuple(int(x) for x in self.latch)
        steps, _ = plan(self.facing(), state, target, self.n)
        k = self.facing()
        for kind, v in steps:
            if kind == "F":
                self.wq += [("F",)] * v
                k = (k + v) % self.n
            else:
                self.wq += [("P", v), ("L", v)]

    # ---- preselect planning (the writer must be idle: the turret at a station, the cam at rest)
    def queue_stage(self, on: set):
        """Knocks so that the staged state is exactly `on` (forks untouched). Visits the
        modules forward in turn. Returns the station the turret ends at."""
        s = self.station()
        if s is None:
            raise RuntimeError("turret not at a station")
        todo = sorted(((self.spm * j - s) % self.S, j) for j in range(self.n) if self.staged[j] != (j in on))
        pos = 0
        for d, j in todo:
            self.wq += [("F",)] * (d - pos)
            pos = d
            self.wq += [("P", j), ("L", j)]
        return (s + pos) % self.S

    def queue_commit(self, s_end, hold=False):
        """To the next commit station and commit (hold: stop just short of it)."""
        self.wq += [("F",)] * (0 if s_end % self.spm else 1)
        self.wq.append(("CP",) if hold else ("C",))

    def wait_commit(self, n0, t_max=3.0):
        """Step until a commit has happened (the writer may still finish its turn)."""
        t0 = self.t
        while self.n_commit == n0 and self.t - t0 < t_max:
            self.step()
        if self.w_error:
            raise RuntimeError(self.w_error)
        if self.n_commit == n0:
            raise RuntimeError("commit did not happen")

    def prestage(self, on):
        """Preselect with stage_ahead: stage `on` in the background (the finger may move or
        hold meanwhile) and, with press_hold, wait at a commit station just short of the
        commit, so that the next write(on) only has to finish the turn. No-op otherwise."""
        if not (self.pre and self.stage_ahead) or self.writer_busy or self.c_armed or self.station() is None:
            return False
        on = {self.J(k) for k in on}
        if [j in on for j in range(self.n)] == self.latch:
            return False
        s_end = self.queue_stage(on)
        self.queue_commit(s_end, hold=self.press_hold)
        return True

    def _write_pre(self, on: set):
        target = [j in on for j in range(self.n)]
        if self.latch == target and not self.c_armed:
            return
        self.stop_motor()
        self.wait_writer()
        if self.c_armed:                                          # a held commit can only go on: let it fire
            self.early_commit += int(self.staged != target)
            self.wq.append(("CL",))
            self.wait_writer()
        if self.latch == target:
            return
        s_end = self.queue_stage(on) if self.staged != target else self.station()
        self.queue_commit(s_end)
        self.wait_writer()

    def write(self, on: set, label=""):
        """Make exactly the joints in `on` ON (spec 6.1). Power motor stopped first."""
        if self.pre:
            return self._write_pre({self.J(k) for k in on})
        self.stop_motor()
        on = {self.J(k) for k in on}
        self.wait_writer()
        if self.armed is not None and self.armed not in on:      # a held button: release it first
            self.wq.append(("L", self.armed))
            self.wait_writer()
        elif self.armed is not None:                              # held but should stay as it is: undo the press
            raise RuntimeError("press held on a module that must not toggle")
        if tuple(int(j in on) for j in range(self.n)) == tuple(int(x) for x in self.latch):
            return
        self.queue_plan(on)
        self.wait_writer()

    # ------------------------------------------------------------ controllers
    def prepare(self, on_next: set):
        """Idea 1: while the finger moves, do the forward turns that the next write
        starts with (they do not touch any latch)."""
        if self.pre:
            return                                            # preselect: the end of reciprocate() stages for itself
        if not self.index_ahead or self.writer_busy or self.armed is not None or self.facing() is None:
            return
        target = tuple(int(j in on_next) for j in range(self.n))
        steps, _ = plan(self.facing(), tuple(int(x) for x in self.latch), target, self.n)
        if steps and steps[0][0] == "F":
            self.wq += [("F",)] * steps[0][1]

    def _arrived(self, j, goal, sg):
        w = abs(self.d.qvel[self.va["ring"]])
        v = self.out_vel(j) * sg
        stop = v * (w / (2 * self.alpha) + self.lag) if v > 0 else 0.0
        return (goal - self.out(j)) * sg <= stop

    def _run_group(self, dirn, grp, tg, speed):
        """All of grp is ON. Run the ring; a joint that arrives goes OFF.
        Spec 6.2 as written: stop, write, start again. With press_hold the button of
        the next joint to arrive is pressed in advance (index_ahead: the turret is
        turned to it while the finger moves) and only released at the stop; with
        off_on_the_fly the ring slows down instead of stopping and the release is
        timed so the case dogs catch the output on its goal."""
        goals = {j: self.goal_out(j, tg[j]) for j in grp}
        sg = {j: math.copysign(1.0, goals[j] - self.out(j)) for j in grp}
        remaining = {j for j in grp if sg[j] == dirn}
        if not self.press_hold:
            while remaining:
                hit = self.run_until(dirn, {j: tg[j] for j in remaining}, speed)
                if not hit:
                    break
                remaining -= set(hit)
                if remaining:
                    self.write(remaining)
            return
        w_run = dirn * self.w_nom * speed
        self.w_target = w_run
        releasing = None
        t0 = self.t
        while remaining and self.t - t0 < 8.0:
            nxt = min(remaining, key=lambda j: abs(goals[j] - self.out(j)))
            if (self.index_ahead and not self.writer_busy and self.armed is None and releasing is None
                    and self.facing() is not None and all(self.mode[j] == "in" for j in remaining)):
                self.queue_index_to(nxt)
                self.wq.append(("P", nxt))
            dist = abs(goals[nxt] - self.out(nxt))
            if not self.off_on_fly and releasing is None:
                self.w_target = self._approach(dirn, speed, [dist])
            if self.off_on_fly and releasing is None:
                if dist / self.out_per_joint <= math.radians(self.fly_slow_deg):
                    self.w_target = dirn * self.w_nom * min(speed, self.fly_speed)
                if self.armed == nxt and not self.writer_busy:
                    t_case = (self.cam_case - self.cam_press) / self.w_rev
                    if dist <= abs(self.out_vel(nxt)) * t_case:
                        self.wq.append(("L", nxt))
                        releasing = nxt
            if releasing is not None:
                if any(self._arrived(j, goals[j], sg[j]) for j in remaining - {releasing}):
                    self.stop_motor()                                 # another joint arrives meanwhile: stop
                    self.wait_writer()
                    if self.mode[releasing] == "case":
                        self.fly_done += 1
                    remaining.discard(releasing)
                    releasing = None
                    if remaining:
                        self.w_target = w_run
                    continue
                if self.mode[releasing] == "case" and not self.writer_busy:
                    self.fly_done += 1
                    remaining.discard(releasing)
                    releasing = None
                    self.w_target = w_run
                elif (self.out(releasing) - goals[releasing]) * sg[releasing] > self.pitch / 2:
                    self.stop_motor()                                 # the sleeve did not come out (load)
                    self.wait_writer()
                    remaining.discard(releasing)
                    releasing = None
                    self.w_target = w_run
                self.step()
                continue
            if self._arrived(nxt, goals[nxt], sg[nxt]):
                self.fly_fallback += int(self.off_on_fly)
                self.stop_motor()
                self.wait_writer()
                if self.armed is not None and self.armed != nxt:
                    # another joint got here first: the held one can only be released (it goes
                    # OFF short of its goal; the next pass of move_to finishes it)
                    other = self.armed
                    self.wq.append(("L", other))
                    self.wait_writer()
                    remaining.discard(other)
                    self.early_release += 1
                if self.armed != nxt:
                    self.queue_index_to(nxt)
                    self.wq.append(("P", nxt))
                self.wq.append(("L", nxt))
                self.wait_writer()
                remaining.discard(nxt)
                if remaining:
                    self.w_target = w_run
                continue
            self.step()
        self.stop_motor()
        self.wait_writer()

    def _run_group_pre(self, dirn, grp, tg, speed, then):
        """Preselect. With stage_ahead, while the finger moves the writer stages the state
        wanted when the next joint arrives (the others still ON; after the last one, `then`:
        the joints of the next move) and, with press_hold, waits at the commit station just
        short of the commit. At the arrival the ring stops and one commit switches every
        module at once. Without stage_ahead: stop, stage, commit, go on."""
        goals = {j: self.goal_out(j, tg[j]) for j in grp}
        sg = {j: math.copysign(1.0, goals[j] - self.out(j)) for j in grp}
        remaining = {j for j in grp if sg[j] == dirn}
        if not self.stage_ahead:
            while remaining:
                hit = self.run_until(dirn, {j: tg[j] for j in remaining}, speed)
                if not hit:
                    break
                remaining -= set(hit)
                self.write(remaining if remaining else then)
            return
        w_run = dirn * self.w_nom * speed
        self.w_target = w_run
        planned = None                                          # (staged set, is the final one)
        win = self.cap * self.pitch / 2                         # case dogs' capture window (output rad)
        t0 = self.t
        while remaining and self.t - t0 < 8.0:
            dist = {j: abs(goals[j] - self.out(j)) for j in remaining}
            dmin = min(dist.values())
            # plan once every sleeve is in (the joints then move together, their order is fixed)
            if (planned is None and not self.writer_busy and not self.c_armed and self.station() is not None
                    and all(self.mode[j] == "in" for j in remaining)):
                A = {j for j in remaining if dist[j] - dmin <= 0.5 * win}       # arrive together
                final = not (remaining - A)
                D = set(then) if final else remaining - A
                s_end = self.queue_stage(D)
                if self.press_hold:
                    self.queue_commit(s_end, hold=True)
                planned = (D, final)
                if getattr(self, "debug", False):
                    print(f"   plan t={self.t:.2f} dist={ {self.names[j]: round(math.degrees(v / self.out_per_joint), 2) for j, v in dist.items()} } D={sorted(D)} final={final}")
            self.w_target = self._approach(dirn, speed, [dmin])
            if not any(self._arrived(j, goals[j], sg[j]) for j in remaining):
                self.step()
                continue
            self.stop_motor()
            A = {j for j in remaining if self._arrived(j, goals[j], sg[j]) or abs(goals[j] - self.out(j)) <= win}
            n0 = self.n_commit
            if getattr(self, "debug", False):
                print(f"   stop t={self.t:.2f} A={sorted(A)} planned={planned} armed={self.c_armed} busy={self.writer_busy} "
                      f"jdeg={[round(math.degrees(self.out(j) / self.out_per_joint), 2) for j in range(self.n)]}")
            ok = planned is not None and all(j in planned[0] for j in remaining - A) and \
                (not planned[1] or remaining <= A)
            if ok:
                while self.writer_busy and not self.c_armed:          # staging not finished yet
                    self.step()
                if self.c_armed:
                    self.wq.append(("CL",))
                else:
                    self.queue_commit(self.station())
                self.wait_commit(n0)
                final = planned[1]
            else:                                                     # not what was staged: stage again
                self.wait_writer()
                if self.c_armed:
                    self.wq.append(("CL",))
                    self.wait_writer()
                    self.early_commit += 1
                final = not (remaining - A)
                D = set(then) if final else remaining - A
                if [j in D for j in range(self.n)] != self.latch:
                    s_end = self.queue_stage(D)
                    self.queue_commit(s_end)
                    self.wait_commit(self.n_commit)
            self.run_for(0.01)
            # arrived joints still ON (staged before they turned out to arrive too) come next, at once
            remaining = set() if final else {j for j in remaining if self.latch[j]}
            planned = None
            if remaining:
                self.w_target = w_run
        self.stop_motor()

    def move_to(self, targets: dict, speed=1.0, max_iter=12, then=None):
        """Spec 6.2: ON the joints that move the same way, run, OFF each joint when
        it gets there, then the joints that move the other way. A joint has
        arrived when its output is inside the case dogs' capture range of its goal
        (it then snaps onto the goal when it goes OFF). `then`: joints the next move
        starts with (preselect only: they are staged during this move and switched
        ON by the commit that ends it; otherwise all end OFF)."""
        tg = {self.J(k): v for k, v in targets.items()}
        nxt = {self.J(k) for k in then} if (then and self.pre) else set()
        tol = 0.8 * self.cap * self.pitch / 2
        for _ in range(max_iter):
            rem = {j: self.goal_out(j, v) - self.out(j) for j, v in tg.items()}
            # a joint left ON for the next move (preselect `then`) is held by the motor, not snapped
            # onto the case dogs: it has arrived when it is inside their capture window
            rem = {j: e for j, e in rem.items() if abs(e) > (self.cap * self.pitch / 2 if self.latch[j] else tol)}
            if not rem:
                break
            up = {j for j, e in rem.items() if e > 0}
            down = {j for j, e in rem.items() if e < 0}
            grp, dirn = (up, +1) if len(up) >= len(down) else (down, -1)
            self.write(grp)
            if self.pre:
                other = down if dirn > 0 else up
                self._run_group_pre(dirn, grp, tg, speed, other or nxt)
            else:
                self._run_group(dirn, grp, tg, speed)
        self.write(nxt)

    def reciprocate(self, joints, lo: dict, hi: dict, cycles=3, speed=1.0, lead=None, then=None):
        """Spec 6.3: ON once, then only the motor reverses. `then` (preselect): the joints
        the next move starts with; they are staged while the finger goes back and forth,
        and one commit at the end switches these joints OFF and the next ones ON."""
        js = [self.J(k) for k in joints]
        self.write(set(js))
        lead = self.J(lead) if lead is not None else js[0]
        nxt = {self.J(k) for k in then} if (then is not None and self.pre) else None
        if nxt is None or not self.prestage(nxt):
            self.prepare(set())                               # turret toward the first module to switch OFF
        for _ in range(cycles):
            self.run_until(+1, {lead: hi[self.names[lead]]}, speed, approach=False)
            self.run_until(-1, {lead: lo[self.names[lead]]}, speed, approach=False)
        if nxt is not None:
            self.stop_motor()
            win = self.cap * self.pitch / 2
            if all(abs(self.goal_out(j, lo[self.names[j]]) - self.out(j)) <= win for j in js):
                self._write_pre(nxt)                          # every joint is on its case-dog position: one commit
                return
            self.recip_fallback = getattr(self, "recip_fallback", 0) + 1
        # the other joints follow the lead only roughly (their dogs engaged at other
        # phases): put each on its own case-dog position before they go OFF
        self.move_to({self.names[j]: lo[self.names[j]] for j in js}, speed, then=then)

    def hold_with_load(self, F, t_ramp=0.4, t_hold=0.8, then=None):
        self.write(set())
        if then:
            self.prestage(then)                               # preselect: stage the next move while holding
        q0 = np.degrees(self.q())
        n = int(t_ramp / self.dt)
        for i in range(n):
            self.tip_force = F * (i + 1) / n
            self.step()
        self.run_for(t_hold)
        dq = np.degrees(self.q()) - q0
        for i in range(n):
            self.tip_force = F * (1 - (i + 1) / n)
            self.step()
        self.tip_force = 0.0
        self.d.xfrc_applied[:] = 0
        return dq
