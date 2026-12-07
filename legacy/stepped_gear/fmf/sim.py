"""Run the provisional stepped-gear finger in MuJoCo (spec ch. 6, first version).

- Motor: voltage from a PI speed loop on the common shaft (encoder), with a
  trapezoidal speed reference (accel limit). Current = (V - Ke N w) / R.
- Writing: only with the motor stopped. The writer carriage moves to the dial,
  the sector gear turns it step by step; while the stage changes the output is
  held by the no-back clutch (= stop: drum fixed at its current angle). At the
  end the new ratio and the offset computed from the current angles go into
  eq_data (spec 6.2).
- Writer and dials are kinematic (position set each step, speed-limited).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .mjcf import build
from .params import load_config, rpm

STAGES = {"F1": 1.0, "F2": 0.5, "F4": 0.25, "S": 0.0, "R4": -0.25, "R2": -0.5, "R1": -1.0}


@dataclass
class Frame:
    t: float
    xpos: np.ndarray
    xquat: np.ndarray
    tendons: list
    info: dict


class FingerSim:
    def __init__(self, cfg=None, N=14, dt=2e-4, record_fps=60):
        self.cfg = cfg or load_config()
        self.xml, self.meta = build(self.cfg, N, dt)
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.d = mujoco.MjData(self.m)
        m, meta = self.m, self.meta
        self.n = meta["n"]
        self.lay = meta["layout"]
        self.names = meta["names"]
        self.mot = meta["motor"]
        self.N = N
        self.dt = dt
        self.red = meta["red"]
        self.w_nom = rpm(self.cfg["drive"]["shaft_rpm"])
        self.alpha = 400.0                       # shaft accel limit of the reference [rad/s^2]
        self.jq = [m.joint(nm).qposadr[0] for nm in self.names]
        self.q_shaft = m.joint("shaft").qposadr[0]
        self.v_shaft = m.joint("shaft").dofadr[0]
        self.q_drum = [m.joint(f"drum_{j}").qposadr[0] for j in range(self.n)]
        self.eq_stage = [m.equality(f"stage_{j}").id for j in range(self.n)]
        self.q_dial = [m.joint(f"dial_{j}").qposadr[0] for j in range(self.n)]
        self.v_dial = [m.joint(f"dial_{j}").dofadr[0] for j in range(self.n)]
        self.q_car = m.joint("carriage").qposadr[0]
        self.v_car = m.joint("carriage").dofadr[0]
        self.q_wg = m.joint("wgear").qposadr[0]
        self.v_wg = m.joint("wgear").dofadr[0]
        w = self.cfg["writer"]
        sv = self.cfg["parts"]["servo"]
        self.servo_w = math.radians(60 / (sv["speed_s_per_60deg"] * w["servo_speed_factor"]))
        self.settle = w["settle_s"]
        self.dial_step = 2 * math.pi / w["dial_teeth"]
        self.wg_step = 2 * math.pi / w["writer_teeth"]
        self.wg_engage = (w["writer_gap_teeth"] + 1) / 2
        # carriage speed: servo1 -> step-up -> pinion, sized so the whole row of dials
        # (as placed in this model) is covered by the servo's range
        travel = self.lay.x_gb[-1] - self.lay.x_gb[0]
        self.car_v = max(travel, 1e-3) / math.radians(w["servo1_range_deg"]) * self.servo_w
        self.dial_order = self.cfg["gearbox"]["dial_order"]
        self.record_dt = 1 / record_fps
        self.frames: list[Frame] = []
        self.phase = ""
        self.stage = ["S"] * self.n
        self.w_ref = 0.0
        self.w_target = 0.0
        self.integ = 0.0
        self.V = 0.0
        self.car_x = 0.0
        self.wg = 0.0
        self.dial = [self.dial_order.index("S") * self.dial_step] * self.n
        self.writer_busy = ""
        self._next_rec = 0.0
        self._init_tendons()
        for j in range(self.n):
            self._set_stage(j, "S")

    # ---------------- setup
    def _init_tendons(self):
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        k, T0 = self.meta["k_tendon"], self.meta["pretension"]
        m.tendon_lengthspring[:, 0] = 0.0
        m.tendon_lengthspring[:, 1] = d.ten_length - T0 / k
        mujoco.mj_forward(m, d)

    # ---------------- helpers
    @property
    def t(self):
        return self.d.time

    def q(self):
        return np.array([self.d.qpos[a] for a in self.jq])

    def _set_stage(self, j, name):
        m, d = self.m, self.d
        r = STAGES[name]
        c1 = r / self.red * self.meta["drum_scale"]
        c0 = d.qpos[self.q_drum[j]] - c1 * d.qpos[self.q_shaft]
        m.eq_data[self.eq_stage[j], :5] = [c0, c1, 0, 0, 0]
        self.stage[j] = name

    def _kinematic(self):
        d = self.d
        d.qpos[self.q_car] = self.car_x
        d.qvel[self.v_car] = 0
        d.qpos[self.q_wg] = self.wg
        d.qvel[self.v_wg] = 0
        for j in range(self.n):
            d.qpos[self.q_dial[j]] = self.dial[j]
            d.qvel[self.v_dial[j]] = 0

    def step(self):
        m, d = self.m, self.d
        # speed reference (trapezoid) and PI loop -> voltage
        dw = self.alpha * self.dt
        self.w_ref += max(-dw, min(dw, self.w_target - self.w_ref))
        w = d.qvel[self.v_shaft]
        mot, N = self.mot, self.N
        e = self.w_ref - w
        V_ff = mot.Ke * N * self.w_ref + mot.R * mot.I0 * np.sign(self.w_ref)
        V = V_ff + 2.0 * e + self.integ
        Vc = float(np.clip(V, -mot.V_nom, mot.V_nom))
        if V == Vc:
            self.integ += 40.0 * e * self.dt
        self.V = Vc
        d.ctrl[0] = Vc
        self._kinematic()
        mujoco.mj_step(m, d)
        self._kinematic()
        if d.time + 1e-12 >= self._next_rec:
            self._record()
            self._next_rec += self.record_dt

    def _record(self):
        m, d = self.m, self.d
        tens = []
        for i in range(m.ntendon):
            a, nw = d.ten_wrapadr[i], d.ten_wrapnum[i]
            tens.append(d.wrap_xpos[a:a + nw].reshape(-1, 3).copy())
        w = d.qvel[self.v_shaft]
        I = (self.V - self.mot.Ke * self.N * w) / self.mot.R
        ten_force = []
        for i in range(m.ntendon):
            L = d.ten_length[i]
            ten_force.append(max(0.0, (L - m.tendon_lengthspring[i, 1]) * self.meta["k_tendon"]))
        self.frames.append(Frame(d.time, d.xpos.copy(), d.xquat.copy(), tens, dict(
            rpm=w * 60 / (2 * math.pi), V=self.V, I=I, stage=list(self.stage), q=np.degrees(self.q()).tolist(),
            phase=self.phase, writer=self.writer_busy, T=ten_force)))

    def run_for(self, T):
        n = int(round(T / self.dt))
        for _ in range(n):
            self.step()

    # ---------------- actions
    def _servo_move(self, attr, target, speed, j=None):
        """Move a kinematic coordinate at constant speed (servo), stepping the sim."""
        while True:
            cur = getattr(self, attr) if j is None else getattr(self, attr)[j]
            err = target - cur
            if abs(err) < 1e-9:
                break
            stepv = math.copysign(min(abs(err), speed * self.dt), err)
            if j is None:
                setattr(self, attr, cur + stepv)
            else:
                getattr(self, attr)[j] = cur + stepv
            self.step()
        self.run_for(self.settle)

    def stop_motor(self):
        self.w_target = 0.0
        while abs(self.w_ref) > 0 or abs(self.d.qvel[self.v_shaft]) > 0.5:
            self.step()
        self.run_for(0.05)

    def write(self, stages: dict):
        """stages: {joint name or index: stage name}. Motor must be stopped."""
        self.stop_motor()
        todo = []
        for key, st in stages.items():
            j = self.names.index(key) if isinstance(key, str) else key
            if self.stage[j] != st:
                todo.append((j, st))
        todo.sort(key=lambda js: abs(self.lay.x_gb[js[0]] - (self.lay.x_gb[0] + self.car_x)))
        for j, st in todo:
            self.writer_busy = f"{self.names[j]}: {self.stage[j]} → {st}"
            x = self.lay.x_gb[j] - self.lay.x_gb[0]
            self._servo_move("car_x", x, self.car_v)
            k_from = self.dial_order.index(self.stage[j])
            k_to = self.dial_order.index(st)
            steps = k_to - k_from
            sgn = 1 if steps > 0 else -1
            # engage: turn the sector gear until its first tooth meets the dial
            self._servo_move("wg", -sgn * self.wg_engage * self.wg_step, self.servo_w)
            # hold the output while the stage changes (no-back clutch)
            self._set_stage(j, "S")
            # turn the dial one step at a time (dial and sector gear move together)
            for _ in range(abs(steps)):
                start_d, start_w = self.dial[j], self.wg
                n_sub = max(1, int(self.wg_step / (self.servo_w * self.dt)))
                for s in range(1, n_sub + 1):
                    self.wg = start_w - sgn * self.wg_step * s / n_sub
                    self.dial[j] = start_d + sgn * self.dial_step * s / n_sub
                    self.step()
            self._set_stage(j, st)
            self.run_for(self.settle)
            self._servo_move("wg", 0.0, self.servo_w)
        self.writer_busy = ""

    def run_until(self, direction: int, joint, target_deg: float, t_max=3.0, speed=1.0):
        """Spin the shaft until `joint` reaches target_deg, starting to brake early
        by the predicted stopping distance (joint rate * shaft speed / 2 alpha)."""
        j = self.names.index(joint) if isinstance(joint, str) else joint
        self.w_target = direction * self.w_nom * speed
        t0 = self.t
        dof = self.m.joint(self.names[j]).dofadr[0]
        sgn = math.copysign(1.0, target_deg - math.degrees(self.d.qpos[self.jq[j]]))
        while self.t - t0 < t_max:
            q = math.degrees(self.d.qpos[self.jq[j]])
            qd = math.degrees(self.d.qvel[dof]) * sgn
            w = abs(self.d.qvel[self.v_shaft])
            stop = qd * w / (2 * self.alpha) if (w > 1e-6 and qd > 0) else 0.0
            if (target_deg - q) * sgn <= stop:
                break
            self.step()
        self.stop_motor()

    def pause(self, T):
        self.run_for(T)
