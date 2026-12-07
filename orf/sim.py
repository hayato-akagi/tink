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

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .mjcf import build
from .params import load_config
from .writer import GearMotor, LatchTrain, plan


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
        self.ring_ref = None
        self.I_lim = c["parts"]["power_driver"]["I_peak_allowed"]
        self.w_ref = self.w_target = self.integ = self.V = 0.0
        # writer
        wm = GearMotor.from_config(c["parts"]["writer_motor"])
        self.w_writer = 2 * math.pi / 0.605              # one turn in 0.6 s (checkpoint 1, section 7)
        self.t_settle = c["writer"]["timing"]["settle_s"]
        self.t_reverse = c["writer"]["timing"]["reverse_s"]
        self.gen, self.cam = meta["geneva"], meta["cam"]
        self.theta_d = math.pi                           # driver at the middle of its dwell
        self.psi0 = float(self.gen.star_angle(self.theta_d))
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
        self.latch = [False] * self.n
        self.pressed = [False] * self.n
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

    def facing(self):
        """Module the push rod faces (None while the turret moves)."""
        k = self.turret / (math.pi / 2)
        return int(round(k)) % self.n if abs(k - round(k)) < 0.02 else None

    def _eq_force(self, eid):
        d = self.d
        rows = np.where((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eid))[0]
        return float(np.sum(d.efc_force[rows])) if len(rows) else 0.0

    # ------------------------------------------------------------ rules: latch and clutch
    def _latch_and_clutch(self):
        d, m = self.d, self.m
        k = self.facing()
        y = float(self.cam.y(np.array([self.cam_rel]))[0])
        for j in range(self.n):
            rest = self.b_on if self.latch[j] else self.b_off
            xb = rest
            if k == j:
                xb = min(max(rest, self.tip_rest + y), self.b_bot)
            if xb >= self.b_need:
                self.pressed[j] = True
            elif self.pressed[j] and xb < self.b_need - 0.2:
                self.pressed[j] = False
                self.latch[j] = not self.latch[j]            # heart cam: the state changes on release
                self.events.append((self.t, j, "ON" if self.latch[j] else "OFF"))
                rest = self.b_on if self.latch[j] else self.b_off
                xb = max(rest, xb) if k == j else rest
            self.xb[j] = xb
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
            self.mode[j] = mode
            if mode == "in":
                self.sleeve[j] = self.lt.s_travel if not self.stuck[j] else self.lt.s_travel
            elif mode == "case":
                self.sleeve[j] = min(max(s_fork, 0.0), self.h) if not self.stuck[j] else 0.0
            else:
                self.sleeve[j] = min(max(s_fork, self.h), self.g)

    # ------------------------------------------------------------ kinematic parts
    def _kinematic(self):
        d = self.d
        qa, va = self.qa, self.va
        ring = d.qpos[qa["ring"]]
        lay = ring * self.G_ri                                   # pinion turns like the inputs
        tr = self.cfg["drive"]["transfer"]
        sets = {"lay": lay, "cgear": -lay * tr["z_layshaft"] / tr["z_center"],
                "wshaft": self.wm_angle, "g1": self.theta_d, "drv": -self.theta_d,
                "turret": self.turret, "cam": self.turret - self.cam_rel}
        k = self.facing()
        y = float(self.cam.y(np.array([self.cam_rel]))[0])
        tip = self.tip_rest + y
        if k is not None and tip > self.b_bot:
            y -= tip - self.b_bot                                # the tip spring takes the rest
        sets["rod"] = y * 1e-3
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
        e = self.w_ref + self.kpos * (self.ring_ref - ring) - w
        V_ff = (mot.Ke * self.G_mr * self.w_ref + mot.R * mot.I0 * np.sign(self.w_ref)
                + self.meta["J_ring"] * a_ref / self.meta["gain"])          # inertia feedforward
        V = V_ff + self.kp * e + self.integ
        lo, hi = mot.Ke * wm - mot.R * self.I_lim, mot.Ke * wm + mot.R * self.I_lim
        Vc = float(np.clip(V, max(lo, -mot.V_nom), min(hi, mot.V_nom)))
        if V == Vc:
            self.integ += self.ki * e * self.dt
        self.V = Vc
        d.ctrl[0] = Vc
        if self.tip_force:
            self._apply_tip_force()
        self._latch_and_clutch()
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
            a, nw = d.ten_wrapadr[i], d.ten_wrapnum[i]
            tens.append(d.wrap_xpos[a:a + nw].reshape(-1, 3).copy())
        k = self.meta["k_tendon"]
        T = [max(0.0, (d.ten_length[i] - m.tendon_lengthspring[i, 1]) * k) for i in range(m.ntendon)]
        wm = d.qvel[self.va["ring"]] * self.G_mr
        fk = self.facing()
        self.frames.append(Frame(d.time, d.xpos.copy(), d.xquat.copy(), tens, dict(
            rpm=wm * 60 / (2 * math.pi), V=self.V, I=self.current(), q=np.degrees(self.q()).tolist(), T=T,
            latch=[int(x) for x in self.latch], mode=[("stuck" if s else md) for md, s in zip(self.mode, self.stuck)],
            wdir=self.wdir, nf=self.n_fwd, nr=self.n_rev, tur=(-1 if fk is None else fk),
            ph=self.phase, wr=self.writer_text, F=self.tip_force)))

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

    def run_until(self, direction, targets: dict, speed=1.0, t_max=4.0):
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
    def _writer_turn(self, direction):
        self.wdir = direction
        done = 0.0
        while done < 2 * math.pi:
            da = min(self.w_writer * self.dt, 2 * math.pi - done)
            done += da
            self.wm_angle += direction * da
            if direction > 0:
                self.theta_d += da
            else:
                self.cam_rel += da
            self.step()
        if direction > 0:
            self.n_fwd += 1
        else:
            self.n_rev += 1
            self.cam_rel = 0.0
        self.wdir = 0
        self.run_for(self.t_settle)

    def write(self, on: set, label=""):
        """Make exactly the joints in `on` ON (spec 6.1). Power motor stopped first."""
        self.stop_motor()
        on = {self.J(k) for k in on}
        target = tuple(int(j in on) for j in range(self.n))
        state = tuple(int(x) for x in self.latch)
        if target == state:
            return
        k = self.facing()
        steps, _ = plan(k, state, target, self.n)
        prev = None
        for kind, v in steps:
            if prev is not None and prev != kind:
                self.run_for(self.t_reverse)
            if kind == "F":
                for i in range(v):
                    self.writer_text = f"正転 {i + 1}/{v}：ターレットを隣へ"
                    self._writer_turn(+1)
            else:
                to = "OFF" if self.latch[v] else "ON"
                self.writer_text = f"逆転：{self.names[v]} をノック → {to}"
                self._writer_turn(-1)
                if self.latch[v] != (to == "ON"):
                    raise RuntimeError(f"knock on {self.names[v]} did not switch the latch")
            prev = kind
        self.writer_text = ""

    # ------------------------------------------------------------ controllers
    def move_to(self, targets: dict, speed=1.0, max_iter=12):
        """Spec 6.2: ON the joints that move the same way, run, stop and OFF a joint
        when it gets there, then the joints that move the other way. A joint has
        arrived when its output is inside the case dogs' capture range of its goal
        (it then snaps onto the goal when it goes OFF)."""
        tg = {self.J(k): v for k, v in targets.items()}
        tol = 0.8 * self.cap * self.pitch / 2
        for _ in range(max_iter):
            rem = {j: self.goal_out(j, v) - self.out(j) for j, v in tg.items()}
            rem = {j: e for j, e in rem.items() if abs(e) > tol}
            if not rem:
                break
            up = {j for j, e in rem.items() if e > 0}
            down = {j for j, e in rem.items() if e < 0}
            grp, dirn = (up, +1) if len(up) >= len(down) else (down, -1)
            self.write(grp)
            while grp:
                hit = self.run_until(dirn, {j: tg[j] for j in grp}, speed)
                if not hit:
                    break
                grp = grp - set(hit)
                if grp:
                    self.write(grp)
        self.write(set())

    def reciprocate(self, joints, lo: dict, hi: dict, cycles=3, speed=1.0, lead=None):
        """Spec 6.3: ON once, then only the motor reverses."""
        js = [self.J(k) for k in joints]
        self.write(set(js))
        lead = self.J(lead) if lead is not None else js[0]
        for _ in range(cycles):
            self.run_until(+1, {lead: hi[self.names[lead]]}, speed)
            self.run_until(-1, {lead: lo[self.names[lead]]}, speed)

    def hold_with_load(self, F, t_ramp=0.4, t_hold=0.8):
        self.write(set())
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
