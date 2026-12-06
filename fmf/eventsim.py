"""Stage-A event model of the escapement drive (numpy, fixed-step RK4).

Continuous part: motor (with inductance), shaft (+ flywheel), n linear torsional
resonators.
Escapement per channel k (lever pivoted on the hub, two pallets, one tooth per
full ring cycle):
  * entry pallet locks; ring angle crosses +threshold upward  -> release
  * exit  pallet locks; ring angle crosses -threshold downward -> release
  Between |phi| = threshold - zone and threshold the ring pin pushes the lever
  out of the lock: the ring feels a friction torque (dissipative) and a draw
  torque (conservative, pushes back toward the lock). Their work over the zone
  equals the unlock work. Turning back inside the zone counts as a failed attempt.
After a release the sleeve slips one beat (half tooth) under net torque
T_drag - g*tau_nut, relative speed capped at the shaft speed (the sleeve cannot
turn backward in the world). On arrival it drops onto the other pallet: its
relative momentum is taken from the shaft as an impulse. If at that instant the
ring pin is inside the unlock zone of the now-locking pallet, a fraction
leak_fraction(k) of the drop energy goes into the ring (worst-case sign).
Optionally (E_imp) a fixed energy is given to the ring at every release.
Nut of joint j: g*(s[A_j] - s[B_j]). Finger is quasi-static.
Amplitude control per drive: fixed, or kick -> hold once the joint has moved
detect_deg in the channel's direction (as seen by a joint-angle sensor).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import finger as fg


@dataclass
class Drive:
    """Channel on between t_on and t_off with raised-cosine ramps.

    amp: fixed amplitude [V]. If hold is given, starts at amp (kick) and switches
    to hold after the joint is seen to move.
    """
    channel: int
    t_on: float
    t_off: float = math.inf
    amp: float | None = None
    hold: float | None = None
    t_hold: float = math.inf      # set by the sim when the switch happens
    q_on: float | None = None     # joint angle at t_on (set by the sim)


def window(t, t_on, t_off, ramp, ramp_off=None, brake_time=0.0, brake_gain=0.0):
    """Envelope: raised-cosine on (ramp), and at t_off either a raised-cosine
    off ramp, or (brake_time > 0) an anti-phase burst of brake_gain for
    brake_time, followed by zero."""
    ramp_off = ramp if ramp_off is None else ramp_off
    if t <= t_on:
        return 0.0
    if t > t_off:
        if brake_time > 0:
            return -brake_gain if t <= t_off + brake_time else 0.0
        if t >= t_off + ramp_off:
            return 0.0
        return 0.5 + 0.5 * math.cos(math.pi * (t - t_off) / ramp_off)
    if t < t_on + ramp:
        return 0.5 - 0.5 * math.cos(math.pi * (t - t_on) / ramp)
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
    failed: np.ndarray           # zone entries that turned back
    late: np.ndarray             # releases while the sleeve was still slipping
    beat_times: list = field(default_factory=list)   # (t, channel, moved)
    E_drop: float = 0.0
    E_leak: np.ndarray | None = None
    clipped_frac: float = 0.0
    w_min: float = 0.0
    drives: list = field(default_factory=list)
    s: np.ndarray | None = None   # sleeve lags (MuJoCo only)


class EventSim:
    def __init__(self, d, amps, drives: list[Drive], *, clip=True, tip_force=0.0,
                 escapement=True, E_imp=None, leak=True, q0=None, dt=None, V_base=None,
                 freqs=None, record_every=1, finger=True):
        self.d = d
        self.amps = np.asarray(amps, dtype=float)
        self.drives = drives
        self.clip = clip
        self.tip_force = tip_force
        self.escapement = escapement
        self.E_imp = d.E_imp_fixed if E_imp is None else E_imp
        self.leak = leak and self.E_imp is None
        self.leak_frac = np.array([d.leak_fraction(k) for k in range(d.n_ch)])
        self.freqs = d.drive_freqs if freqs is None else np.asarray(freqs)
        self.finger = finger
        sim = d.cfg["sim"]
        if dt is None:
            dt = 1.0 / (sim["points_per_period"] * float(np.max(self.freqs)))
            if d.L > 0:
                dt = min(dt, sim["min_tau_ratio"] * d.L / d.R)
        self.dt = dt
        self.V_base = d.base_voltage()[0] if V_base is None else V_base
        self.q0 = np.radians([45.0, 50.0, 40.0]) if q0 is None else np.asarray(q0, float)
        self.x0 = fg.collars_from_joints(d, self.q0)
        self.record_every = record_every
        self.T_mfric = d.I0 * d.Kt * d.N * d.eta_gear
        self.J_eff = d.J_eff
        ct = d.cfg["control"]
        self.detect = math.radians(ct.get("detect_deg", 0.5))
        self.t_switch = ct.get("hold_switch_time", 0.05)
        self.ramp_off = ct.get("ramp_off_time", d.ramp)
        self.brake_cycles = ct.get("brake_cycles", 0.0)
        self.brake_gain = ct.get("brake_gain", 1.0)

    # ------------------------------------------------------------------
    def _amp(self, dr, t):
        a = self.amps[dr.channel] if dr.amp is None else dr.amp
        if dr.hold is not None and t > dr.t_hold:
            x = min((t - dr.t_hold) / self.t_switch, 1.0)
            a = a + (dr.hold - a) * x
        return a

    def voltage(self, t):
        v = self.V_base
        for dr in self.drives:
            f = self.freqs[dr.channel]
            w = window(t, dr.t_on, dr.t_off, self.d.ramp, self.ramp_off, self.brake_cycles / f, self.brake_gain)
            if w:
                v += self._amp(dr, t) * w * math.sin(2 * math.pi * f * t)
        return v

    def _deriv(self, w, i, phi, dphi, T_load, V, zs=None):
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
            spring = spring + np.where(inz, side * Tdr + Tf * np.tanh(dphi / 0.05), 0.0)
        Tm = d.eta_gear * d.N * d.Kt * cur
        dw = (Tm - self.T_mfric - d.T_bearing - T_load + spring.sum()) / d.J_shaft
        ddphi = -dw - spring / d.J_r
        return dw, di, dphi, ddphi

    # ------------------------------------------------------------------
    def _nut_torque_needed(self, F_res):
        Tr, Tl = self.d.screw(abs(F_res))
        return Tr if F_res >= 0 else Tl

    def _F_res(self, tension, k):
        """Tendon force resisting channel k's motion (> 0 resists)."""
        d = self.d
        return d.ch_dir[k] * tension[d.ch_joint[k]]

    def _zone_torques(self, tension):
        d = self.d
        Tf = np.empty(d.n_ch); Tdr = np.empty(d.n_ch)
        for k in range(d.n_ch):
            T_pal = max(d.T_drag[k] - d.g_diff * self._F_res(tension, k) * d.lead / (2 * math.pi), 0.0)
            ef, edr = d.unlock_split(T_pal)
            Tf[k], Tdr[k] = ef / d.zone, edr / d.zone
        return Tf, Tdr

    def joint_angles(self, s):
        d = self.d
        nut = np.zeros(d.n_joints)
        for j in range(d.n_joints):
            a, b = d.joint_A[j], d.joint_B[j]
            nut[j] = d.g_diff * ((s[a] if a >= 0 else 0.0) - (s[b] if b >= 0 else 0.0))
        x = self.x0 + d.lead / (2 * math.pi) * nut
        return fg.joints_from_collars(d, x)

    def run(self, T_end, w0=None, phi0=None, dphi0=None):
        d = self.d
        n = d.n_ch
        dt = self.dt
        nsteps = int(round(T_end / dt))
        w = d.Omega if w0 is None else w0
        i = (self.voltage(0.0) - d.Ke * d.N * w) / d.R
        phi = np.zeros(n) if phi0 is None else np.array(phi0, float)
        dphi = np.zeros(n) if dphi0 is None else np.array(dphi0, float)

        state = np.zeros(n, int)          # 0: entry pallet locks, 1: exit pallet locks
        s = np.zeros(n)                   # sleeve lag (cumulative, rad)
        target = np.zeros(n)
        v = np.zeros(n)
        slipping = np.zeros(n, bool)
        alpha = np.zeros(n)
        tau_needed = np.zeros(n)
        beats = np.zeros(n, int); moved = np.zeros(n, int); blocked = np.zeros(n, int)
        failed = np.zeros(n, int); late = np.zeros(n, int)
        E_leak = np.zeros(n)
        beat_times = []
        E_drop = 0.0
        n_clip = 0
        w_min = w

        q = self.joint_angles(s)
        tension = fg.tendon_tensions(d, q, self.tip_force) if self.finger else np.zeros(d.n_joints)
        in_zone = np.zeros(n, bool)
        zone_Tf, zone_Tdr = self._zone_torques(tension)

        nrec = nsteps // self.record_every + 1
        rec_t = np.empty(nrec); rec_V = np.empty(nrec); rec_Vc = np.empty(nrec)
        rec_i = np.empty(nrec); rec_w = np.empty(nrec)
        rec_phi = np.empty((nrec, n)); rec_q = np.empty((nrec, d.n_joints))
        ri = 0
        lo, hi = d.q_range[:, 0], d.q_range[:, 1]
        tol = 1e-9
        kick_drives = [dr for dr in self.drives if dr.hold is not None]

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

            T_load = 0.0
            for k in range(n):
                T_load += d.g_diff * tau_needed[k] if slipping[k] else d.T_drag[k]

            zs = (np.where(state == 0, 1.0, -1.0), zone_Tf, zone_Tdr) if self.escapement else None
            k1 = self._deriv(w, i, phi, dphi, T_load, V, zs)
            k2 = self._deriv(w + dt/2*k1[0], i + dt/2*k1[1], phi + dt/2*k1[2], dphi + dt/2*k1[3], T_load, V, zs)
            k3 = self._deriv(w + dt/2*k2[0], i + dt/2*k2[1], phi + dt/2*k2[2], dphi + dt/2*k2[3], T_load, V, zs)
            k4 = self._deriv(w + dt*k3[0], i + dt*k3[1], phi + dt*k3[2], dphi + dt*k3[3], T_load, V, zs)
            phi_prev = phi
            w = w + dt/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            i = i + dt/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            phi = phi + dt/6*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
            dphi = dphi + dt/6*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
            tn = t + dt
            w_min = min(w_min, w)

            # sleeve slip kinematics and drop
            for k in np.nonzero(slipping)[0]:
                v[k] = min(v[k] + alpha[k] * dt, max(w, 0.0))
                s[k] += v[k] * dt
                if s[k] >= target[k]:
                    s[k] = target[k]
                    Ed = 0.5 * self.J_eff * v[k] ** 2
                    w -= self.J_eff * v[k] / d.J_shaft
                    E_drop += Ed
                    if self.leak:
                        sd = 1.0 if state[k] == 0 else -1.0
                        if d.th - d.zone <= sd * phi[k] < d.th:
                            El = self.leak_frac[k] * Ed
                            KE = 0.5 * d.J_r[k] * dphi[k] ** 2
                            sgn = math.copysign(1.0, dphi[k]) if dphi[k] else 1.0
                            dphi[k] = sgn * math.sqrt(2 * (KE + El) / d.J_r[k])
                            E_leak[k] += El
                    v[k] = 0.0
                    slipping[k] = False
            q = self.joint_angles(s)

            # kick -> hold switch from the joint-angle sensor
            for dr in kick_drives:
                if dr.q_on is None and tn >= dr.t_on:
                    dr.q_on = q[d.ch_joint[dr.channel]]
                if dr.q_on is not None and dr.t_hold == math.inf:
                    k = dr.channel
                    if d.ch_dir[k] * (q[d.ch_joint[k]] - dr.q_on) >= self.detect:
                        dr.t_hold = tn

            if not self.escapement:
                continue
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
                F_res = self._F_res(tension, k)
                if self.E_imp:
                    KE = 0.5 * d.J_r[k] * dphi[k] ** 2
                    dphi[k] = math.copysign(math.sqrt(2 * max(KE + self.E_imp, 0.0) / d.J_r[k]), dphi[k])
                state[k] ^= 1
                beats[k] += 1
                tau_n = self._nut_torque_needed(F_res)
                T_net = d.T_drag[k] - d.g_diff * tau_n
                s_try = s.copy()
                s_try[k] = (target[k] if slipping[k] else s[k]) + d.beat
                q_try = self.joint_angles(s_try)
                if T_net <= 0 or (self.finger and (np.any(q_try < lo - tol) or np.any(q_try > hi + tol))):
                    blocked[k] += 1
                    beat_times.append((tn, k, False))
                    continue
                beat_times.append((tn, k, True))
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
            if self.finger:
                tension = fg.tendon_tensions(d, q, self.tip_force)
            zone_Tf, zone_Tdr = self._zone_torques(tension)

        return Result(rec_t[:ri], rec_V[:ri], rec_Vc[:ri], rec_i[:ri], rec_w[:ri],
                      rec_phi[:ri], rec_q[:ri], beats, moved, blocked, failed, late,
                      beat_times, E_drop, E_leak, n_clip / (nsteps + 1), w_min, self.drives)


def beats_in(r: Result, k: int, t0: float, t1: float, moved_only=False) -> int:
    return sum(1 for t, c, m in r.beat_times if c == k and t0 <= t <= t1 and (m or not moved_only))
