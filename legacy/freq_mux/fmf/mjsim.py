"""MuJoCo simulation of the resonator bank with the stage-A escapement.

Same drive logic (voltage, kick -> hold, brake) and the same escapement rules
as fmf.eventsim, but the mechanics are MuJoCo's: shaft, rings and sleeves are
bodies, ring springs are joint stiffness/damping, a locked sleeve is held by an
equality constraint, a released sleeve is dragged back by a world-frame torque
-T_drag*tanh(w_world/eps) (which also stops it from turning backward), and on
arrival the equality is switched on again (the soft constraint takes the impact).
The motor current with inductance is integrated exactly over each step
(w held) and applied as a torque.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import finger as fg
from .eventsim import EventSim, Result
from .mjcf import build_mjcf

EPS_W = 0.5   # rad/s, smoothing of the drag sign


class MjSim:
    def __init__(self, d, amps, drives, *, clip=True, escapement=True, E_imp=None, leak=True,
                 dt=None, freqs=None, record_every=1, finger=False, tip_force=0.0, q0=None,
                 lock_timeconst_steps=4.0):
        # reuse the numpy model for the drive logic and the derived settings
        self.ev = EventSim(d, amps, drives, clip=clip, escapement=escapement, E_imp=E_imp, leak=leak,
                           dt=dt, freqs=freqs, record_every=record_every, finger=finger,
                           tip_force=tip_force, q0=q0)
        self.d = d
        self.dt = self.ev.dt
        self.xml = build_mjcf(d, self.dt, lock_timeconst_steps=lock_timeconst_steps)
        self.m = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.m)
        m = self.m
        n = d.n_ch
        self.dof_shaft = m.joint("shaft").dofadr[0]
        self.q_ring = np.array([m.joint(f"ring_{k}").qposadr[0] for k in range(n)])
        self.v_ring = np.array([m.joint(f"ring_{k}").dofadr[0] for k in range(n)])
        self.q_sl = np.array([m.joint(f"sleeve_{k}").qposadr[0] for k in range(n)])
        self.v_sl = np.array([m.joint(f"sleeve_{k}").dofadr[0] for k in range(n)])
        self.b_sl = np.array([m.body(f"sleeve_{k}").id for k in range(n)])
        self.eq = np.array([m.equality(f"lock_{k}").id for k in range(n)])

    def run(self, T_end, w0=None, phi0=None, dphi0=None, i0=None):
        d, ev, m, data = self.d, self.ev, self.m, self.data
        n = d.n_ch
        dt = self.dt
        nsteps = int(round(T_end / dt))
        mujoco.mj_resetData(m, data)
        w = d.Omega if w0 is None else w0
        data.qvel[self.dof_shaft] = w
        if phi0 is not None:
            data.qpos[self.q_ring] = phi0
        if dphi0 is not None:
            data.qvel[self.v_ring] = dphi0
        i = (ev.voltage(0.0) - d.Ke * d.N * w) / d.R if i0 is None else i0
        decay = math.exp(-dt * d.R / d.L) if d.L > 0 else 0.0

        state = np.zeros(n, int)
        s_target = np.zeros(n)
        slipping = np.zeros(n, bool)
        in_zone = np.zeros(n, bool)
        beats = np.zeros(n, int); moved = np.zeros(n, int); blocked = np.zeros(n, int)
        failed = np.zeros(n, int); late = np.zeros(n, int)
        E_leak = np.zeros(n)
        beat_times = []
        E_drop = 0.0
        n_clip = 0
        w_min = w
        for k in range(n):
            m.eq_data[self.eq[k], 0] = 0.0
            data.eq_active[self.eq[k]] = 1

        def lag():
            return -data.qpos[self.q_sl]

        q = ev.joint_angles(lag())
        tension = fg.tendon_tensions(d, q, ev.tip_force) if ev.finger else np.zeros(d.n_joints)
        zone_Tf, zone_Tdr = ev._zone_torques(tension)
        kick_drives = [dr for dr in ev.drives if dr.hold is not None]

        nrec = nsteps // ev.record_every + 1
        rec_t = np.empty(nrec); rec_V = np.empty(nrec); rec_Vc = np.empty(nrec)
        rec_i = np.empty(nrec); rec_w = np.empty(nrec)
        rec_phi = np.empty((nrec, n)); rec_q = np.empty((nrec, d.n_joints)); rec_s = np.empty((nrec, n))
        ri = 0
        T_fric = ev.T_mfric + d.T_bearing

        for step in range(nsteps + 1):
            t = step * dt
            w = data.qvel[self.dof_shaft]
            phi = data.qpos[self.q_ring].copy()
            dphi = data.qvel[self.v_ring].copy()
            Vc = ev.voltage(t)
            V = min(max(Vc, d.V_min), d.V_max) if ev.clip else Vc
            if V != Vc:
                n_clip += 1
            if step % ev.record_every == 0:
                rec_t[ri] = t; rec_V[ri] = V; rec_Vc[ri] = Vc; rec_i[ri] = i; rec_w[ri] = w
                rec_phi[ri] = phi; rec_q[ri] = q; rec_s[ri] = -data.qpos[self.q_sl]; ri += 1
            if step == nsteps:
                break

            # ---- forces for this step
            if d.L > 0:
                i_ss = (V - d.Ke * d.N * w) / d.R
                i_new = i_ss + (i - i_ss) * decay
                i_mid = i_ss + (i - i_ss) * (1 - decay) * d.L / (d.R * dt)  # mean over the step
                data.ctrl[0] = d.eta_gear * d.N * d.Kt * i_mid
                i = i_new
            else:
                data.ctrl[0] = V
                i = (V - d.Ke * d.N * w) / d.R
            data.qfrc_applied[:] = 0.0
            data.xfrc_applied[:] = 0.0
            data.qfrc_applied[self.dof_shaft] = -T_fric
            if ev.escapement:
                side = np.where(state == 0, 1.0, -1.0)
                inz = (side * phi >= d.th - d.zone) & (side * phi < d.th)
                Tz = np.where(inz, side * zone_Tdr + zone_Tf * np.tanh(dphi / 0.05), 0.0)
                data.qfrc_applied[self.v_ring] = -Tz
            w_world = w + data.qvel[self.v_sl]
            data.xfrc_applied[self.b_sl, 3] = -d.T_drag * np.tanh(w_world / EPS_W)

            phi_prev = phi
            mujoco.mj_step(m, data)
            tn = t + dt
            w_min = min(w_min, data.qvel[self.dof_shaft])

            # ---- sleeves: re-lock on arrival
            s = lag()
            for k in np.nonzero(slipping)[0]:
                if s[k] >= s_target[k]:
                    v_rel = -data.qvel[self.v_sl[k]]
                    Ed = 0.5 * d.J_eff * v_rel**2
                    E_drop += Ed
                    m.eq_data[self.eq[k], 0] = -s_target[k]
                    data.eq_active[self.eq[k]] = 1
                    slipping[k] = False
                    if ev.leak:
                        sd = 1.0 if state[k] == 0 else -1.0
                        ph = data.qpos[self.q_ring[k]]
                        if d.th - d.zone <= sd * ph < d.th:
                            El = ev.leak_frac[k] * Ed
                            vr = data.qvel[self.v_ring[k]]
                            KE = 0.5 * d.J_r[k] * vr**2
                            data.qvel[self.v_ring[k]] = math.copysign(1.0, vr or 1.0) * math.sqrt(2 * (KE + El) / d.J_r[k])
                            E_leak[k] += El
            q = ev.joint_angles(s)

            for dr in kick_drives:
                if dr.q_on is None and tn >= dr.t_on:
                    dr.q_on = q[d.ch_joint[dr.channel]]
                if dr.q_on is not None and dr.t_hold == math.inf:
                    k = dr.channel
                    if d.ch_dir[k] * (q[d.ch_joint[k]] - dr.q_on) >= ev.detect:
                        dr.t_hold = tn

            if not ev.escapement:
                continue
            phi = data.qpos[self.q_ring]
            for k in range(n):
                sd = 1.0 if state[k] == 0 else -1.0
                a_prev, a_now = sd * phi_prev[k], sd * phi[k]
                if a_prev < d.th - d.zone <= a_now:
                    in_zone[k] = True
                if in_zone[k] and a_now < d.th - d.zone:
                    in_zone[k] = False
                    failed[k] += 1
                if not (a_prev < d.th <= a_now):
                    continue
                in_zone[k] = False
                F_res = ev._F_res(tension, k)
                if ev.E_imp:
                    vr = data.qvel[self.v_ring[k]]
                    KE = 0.5 * d.J_r[k] * vr**2
                    data.qvel[self.v_ring[k]] = math.copysign(math.sqrt(2 * max(KE + ev.E_imp, 0.0) / d.J_r[k]), vr)
                state[k] ^= 1
                beats[k] += 1
                tau_n = ev._nut_torque_needed(F_res)
                T_net = d.T_drag[k] - d.g_diff * tau_n
                s_try = s.copy()
                s_try[k] = (s_target[k] if slipping[k] else s[k]) + d.beat
                q_try = ev.joint_angles(s_try)
                lo, hi = d.q_range[:, 0], d.q_range[:, 1]
                if T_net <= 0 or (ev.finger and (np.any(q_try < lo - 1e-9) or np.any(q_try > hi + 1e-9))):
                    blocked[k] += 1
                    beat_times.append((tn, k, False))
                    continue
                beat_times.append((tn, k, True))
                moved[k] += 1
                if slipping[k]:
                    late[k] += 1
                    s_target[k] += d.beat
                else:
                    s_target[k] = s[k] + d.beat
                    slipping[k] = True
                    data.eq_active[self.eq[k]] = 0
            if ev.finger:
                tension = fg.tendon_tensions(d, q, ev.tip_force)
            zone_Tf, zone_Tdr = ev._zone_torques(tension)

        return Result(rec_t[:ri], rec_V[:ri], rec_Vc[:ri], rec_i[:ri], rec_w[:ri],
                      rec_phi[:ri], rec_q[:ri], beats, moved, blocked, failed, late,
                      beat_times, E_drop, E_leak, n_clip / (nsteps + 1), w_min, ev.drives, rec_s[:ri])
