"""Stage-A event model of the escapement drive (numpy, fixed-step RK4).

Continuous part: motor (with inductance), shaft, 6 linear torsional resonators.
Events per channel k (two-pallet anchor, one tooth per full ring cycle):
  * entry pallet locked, ring angle crosses +threshold upward  -> release
  * exit  pallet locked, ring angle crosses -threshold downward -> release
  Between |phi| = threshold - zone and threshold the ring pushes the lever out
  of the lock: it feels a friction torque (dissipative) and a draw torque
  (conservative, pushes back toward the lock). Their work over the zone equals
  the unlock work. If the ring turns back inside the zone the draw energy is
  returned and the attempt counts as failed. A release gives the ring E_imp
  (impulse leaking from the wheel; > 0 can self-excite).
After a release the sleeve slips one beat (half tooth) under net torque
T_drag - g*tau_nut, capped so the sleeve never turns backward in the world
frame (relative slip speed <= shaft speed). On arrival it hits the next pallet;
its relative momentum is taken from the shaft as an impulse.
Sleeve 2j (A, close) increases the nut angle of joint j, sleeve 2j+1 (B, open)
decreases it: nut = g*(sA - sB). Finger is quasi-static.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import finger as fg


@dataclass
class Drive:
    """Channel k on between t_on and t_off with raised-cosine ramps."""
    channel: int
    t_on: float
    t_off: float = math.inf
    amp: float | None = None  # V; None -> use default amplitude for the channel


def window(t, t_on, t_off, ramp):
    if t <= t_on or t >= t_off + ramp:
        return 0.0
    if t < t_on + ramp:
        return 0.5 - 0.5 * math.cos(math.pi * (t - t_on) / ramp)
    if t > t_off:
        return 0.5 + 0.5 * math.cos(math.pi * (t - t_off) / ramp)
    return 1.0


@dataclass
class Result:
    t: np.ndarray
    V: np.ndarray
    V_cmd: np.ndarray
    i: np.ndarray
    w: np.ndarray
    phi: np.ndarray
    q: np.ndarray
    beats: np.ndarray            # successful releases per channel
    moved: np.ndarray            # beats that actually moved the sleeve
    blocked: np.ndarray
    failed: np.ndarray           # release attempts without enough ring energy
    late: np.ndarray             # releases while the sleeve was still slipping
    beat_times: list = field(default_factory=list)  # (t, channel)
    E_drop: float = 0.0
    clipped_frac: float = 0.0


class EventSim:
    def __init__(self, d, amps, drives: list[Drive], *, clip=True, tip_force=0.0,
                 escapement=True, E_imp=None, q0=None, dt=None, V_base=None,
                 freqs=None, record_every=1):
        self.d = d
        self.amps = np.asarray(amps, dtype=float)
        self.drives = drives
        self.clip = clip
        self.tip_force = tip_force
        self.escapement = escapement
        self.E_imp = d.E_imp if E_imp is None else E_imp
        self.freqs = d.f if freqs is None else np.asarray(freqs)
        sim = d.cfg["sim"]
        if dt is None:
            dt = 1.0 / (sim["points_per_period"] * float(np.max(self.freqs)))
            if d.L > 0:
                dt = min(dt, sim["min_tau_ratio"] * d.L / d.R)
        self.dt = dt
        self.V_base, I_base = d.base_voltage() if V_base is None else (V_base, None)
        self.q0 = np.radians([30.0, 30.0, 30.0]) if q0 is None else np.asarray(q0, float)
        self.x0 = fg.collars_from_joints(d, self.q0)
        self.record_every = record_every
        # motor friction torque at the shaft (no-load current)
        self.T_mfric = d.I0 * d.Kt * d.N * d.eta_gear
        # sleeve effective inertia (sleeve + reflected nut; finger inertia is negligible)
        self.J_eff = d.J_sleeve + d.g_diff**2 * d.J_nut

    # ------------------------------------------------------------------
    def voltage(self, t):
        v = self.V_base
        for dr in self.drives:
            w = window(t, dr.t_on, dr.t_off, self.d.ramp)
            if w:
                a = self.amps[dr.channel] if dr.amp is None else dr.amp
                v += a * w * math.sin(2 * math.pi * self.freqs[dr.channel] * t)
        return v

    def _deriv(self, t, w, i, phi, dphi, T_load, V, zs=None):
        d = self.d
        if d.L > 0:
            di = (V - d.R * i - d.Ke * d.N * w) / d.L
            cur = i
        else:
            di = 0.0
            cur = (V - d.Ke * d.N * w) / d.R
        spring = d.K * phi + d.C * dphi
        if zs is not None:  # unlock zone torques on the rings (reaction on the hub)
            side, Tf, Tdr = zs
            inz = (side * phi >= d.th - d.zone) & (side * phi < d.th)
            Tz = np.where(inz, side * Tdr + Tf * np.tanh(dphi / 0.05), 0.0)
            spring = spring + Tz
        Tm = d.eta_gear * d.N * d.Kt * cur
        dw = (Tm - self.T_mfric - d.T_bearing - T_load + spring.sum()) / d.J_shaft
        ddphi = -dw - spring / d.J_r
        return dw, di, dphi, ddphi

    # ------------------------------------------------------------------
    def _nut_torque_needed(self, F_res):
        Tr, Tl = self.d.screw(abs(F_res))
        return Tr if F_res >= 0 else Tl

    def _zone_torques(self, tension):
        """Friction and draw torque on each ring inside its unlock zone."""
        d = self.d
        Tf = np.empty(d.n_ch); Tdr = np.empty(d.n_ch)
        for k in range(d.n_ch):
            j = k // 2
            F_res = tension[j] if k % 2 == 0 else -tension[j]
            T_pal = max(d.T_drag - d.g_diff * F_res * d.lead / (2 * math.pi), 0.0)
            ef, edr = d.unlock_split(T_pal)
            Tf[k], Tdr[k] = ef / d.zone, edr / d.zone
        return Tf, Tdr

    def run(self, T_end, w0=None, phi0=None, dphi0=None):
        d = self.d
        n = d.n_ch
        dt = self.dt
        nsteps = int(round(T_end / dt))
        w = d.Omega if w0 is None else w0
        V0 = self.voltage(0.0)
        i = (V0 - d.Ke * d.N * w) / d.R
        phi = np.zeros(n) if phi0 is None else np.array(phi0, float)
        dphi = np.zeros(n) if dphi0 is None else np.array(dphi0, float)

        state = np.zeros(n, int)          # 0: entry pallet locks, 1: exit pallet locks
        s = np.zeros(n)                   # sleeve lag (cumulative, rad)
        target = np.zeros(n)
        v = np.zeros(n)                   # relative slip speed
        slipping = np.zeros(n, bool)
        alpha = np.zeros(n)
        tau_needed = np.zeros(n)
        beats = np.zeros(n, int); moved = np.zeros(n, int); blocked = np.zeros(n, int)
        failed = np.zeros(n, int); late = np.zeros(n, int)
        beat_times = []
        E_drop = 0.0
        n_clip = 0

        def joint_angles(s_):
            nut = d.g_diff * (s_[0::2] - s_[1::2])
            x = self.x0 + d.lead / (2 * math.pi) * nut
            return fg.joints_from_collars(d, x)

        q = joint_angles(s)
        tension = fg.tendon_tensions(d, q, self.tip_force)
        in_zone = np.zeros(n, bool)
        zone_Tf, zone_Tdr = self._zone_torques(tension)

        nrec = nsteps // self.record_every + 1
        rec_t = np.empty(nrec); rec_V = np.empty(nrec); rec_Vc = np.empty(nrec)
        rec_i = np.empty(nrec); rec_w = np.empty(nrec)
        rec_phi = np.empty((nrec, n)); rec_q = np.empty((nrec, d.n_joints))
        ri = 0
        lo, hi = d.q_range[:, 0], d.q_range[:, 1]
        tol = 1e-9

        for step in range(nsteps + 1):
            t = step * dt
            Vc = self.voltage(t)
            V = min(max(Vc, d.V_min), d.V_max) if self.clip else Vc
            if V != Vc:
                n_clip += 1
            if step % self.record_every == 0:
                rec_t[ri] = t; rec_V[ri] = V; rec_Vc[ri] = Vc; rec_i[ri] = i; rec_w[ri] = w
                rec_phi[ri] = phi; rec_q[ri] = q; ri += 1
            if step == nsteps:
                break

            # shaft load from the sleeves (piecewise constant over the step)
            T_load = 0.0
            for k in range(n):
                T_load += d.g_diff * tau_needed[k] if slipping[k] else d.T_drag

            # unlock-zone torques for the currently locking pallet of each channel
            if self.escapement:
                side = np.where(state == 0, 1.0, -1.0)
                zs = (side, zone_Tf, zone_Tdr)
            else:
                zs = None
            # RK4 (voltage held over the step: dt << ripple period)
            k1 = self._deriv(t, w, i, phi, dphi, T_load, V, zs)
            k2 = self._deriv(t, w + dt/2*k1[0], i + dt/2*k1[1], phi + dt/2*k1[2], dphi + dt/2*k1[3], T_load, V, zs)
            k3 = self._deriv(t, w + dt/2*k2[0], i + dt/2*k2[1], phi + dt/2*k2[2], dphi + dt/2*k2[3], T_load, V, zs)
            k4 = self._deriv(t, w + dt*k3[0], i + dt*k3[1], phi + dt*k3[2], dphi + dt*k3[3], T_load, V, zs)
            phi_prev = phi
            w = w + dt/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            i = i + dt/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            phi = phi + dt/6*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
            dphi = dphi + dt/6*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
            tn = t + dt

            # sleeve slip kinematics
            for k in np.nonzero(slipping)[0]:
                v[k] = min(v[k] + alpha[k] * dt, max(w, 0.0))
                s[k] += v[k] * dt
                if s[k] >= target[k]:
                    s[k] = target[k]
                    w -= self.J_eff * v[k] / d.J_shaft   # catch-up impulse from the shaft
                    E_drop += 0.5 * self.J_eff * v[k] ** 2
                    v[k] = 0.0
                    slipping[k] = False
            q = joint_angles(s)

            if not self.escapement:
                continue
            # escapement events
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
                j, is_A = k // 2, (k % 2 == 0)
                F_res = tension[j] if is_A else -tension[j]
                if self.E_imp:
                    KE = 0.5 * d.J_r * dphi[k] ** 2
                    dphi[k] = math.copysign(math.sqrt(2 * max(KE + self.E_imp, 0.0) / d.J_r), dphi[k])
                state[k] ^= 1
                beats[k] += 1
                beat_times.append((tn, k))
                # can the sleeve move?
                tau_n = self._nut_torque_needed(F_res)
                T_net = d.T_drag - d.g_diff * tau_n
                s_try = s.copy()
                s_try[k] = (target[k] if slipping[k] else s[k]) + d.beat
                q_try = joint_angles(s_try)
                if T_net <= 0 or np.any(q_try < lo - tol) or np.any(q_try > hi + tol):
                    blocked[k] += 1
                    continue
                if slipping[k]:
                    late[k] += 1
                    target[k] += d.beat
                else:
                    target[k] = s[k] + d.beat
                    slipping[k] = True
                    v[k] = 0.0
                moved[k] += 1
                alpha[k] = T_net / self.J_eff
                tau_needed[k] = tau_n
            # update tension and zone torques for the next step (quasi-static)
            tension = fg.tendon_tensions(d, q, self.tip_force)
            zone_Tf, zone_Tdr = self._zone_torques(tension)

        return Result(rec_t[:ri], rec_V[:ri], rec_Vc[:ri], rec_i[:ri], rec_w[:ri],
                      rec_phi[:ri], rec_q[:ri], beats, moved, blocked, failed, late,
                      beat_times, E_drop, n_clip / (nsteps + 1))
