"""Linear frequency response: voltage ripple -> shaft speed, ring angles, current.

Model (small-signal around the steady rotation; Coulomb drag is constant and
drops out as long as no sleeve stops in the world frame):
  L di/dt = V - R i - Ke N w
  J_s dw/dt = eta N Kt i + sum_k (K_k phi_k + C_k dphi_k)
  J_r,k (dw/dt + ddphi_k) = -K_k phi_k - C_k dphi_k
"""
from __future__ import annotations

import numpy as np


def frf(d, freqs, C=None, K=None):
    """Return (omega/V, phi/V [nf, nch], i/V) as complex arrays."""
    C = d.C if C is None else np.asarray(C)
    K = d.K if K is None else np.asarray(K)
    s = 2j * np.pi * np.atleast_1d(np.asarray(freqs, dtype=float))
    Zm = d.R + s * d.L
    S = s[:, None]
    D = d.J_r * S**2 + C * S + K
    absorber = ((K + C * S) * d.J_r * S**2 / D).sum(axis=1)
    A = d.J_shaft * s**2 + d.eta_gear * d.N**2 * d.Kt * d.Ke * s / Zm + absorber
    theta = d.eta_gear * d.N * d.Kt / Zm / A
    omega = s * theta
    phi = -d.J_r * S**2 * theta[:, None] / D
    cur = (1 - d.Ke * d.N * s * theta) / Zm
    return omega, phi, cur


def ring_peaks(d, C=None, span=(0.6, 1.7), n=3001, fine=False):
    """Frequency of the ring-amplitude peak for each channel (searched around its uncoupled frequency)."""
    out = []
    f0 = d.f
    for k in range(d.n_ch):
        fr = np.linspace(f0[k] * span[0], f0[k] * span[1], n)
        _, phi, _ = frf(d, fr, C)
        fk = fr[int(np.argmax(np.abs(phi[:, k])))]
        if fine:
            h = fr[1] - fr[0]
            for _ in range(3):
                fr = np.linspace(fk - 2 * h, fk + 2 * h, 401)
                _, phi, _ = frf(d, fr, C)
                fk = fr[int(np.argmax(np.abs(phi[:, k])))]
                h = fr[1] - fr[0]
        out.append(fk)
    return np.array(out)


def escapement_damping(d, E_unlock, freqs=None, amp=None):
    """Equivalent viscous damping that dissipates 2*E_unlock per cycle at amplitude amp.

    Energy lost per cycle by C at amplitude A and angular freq w: pi*C*w*A^2.
    """
    f = d.f_target if freqs is None else np.asarray(freqs)
    A = d.amp_target if amp is None else amp
    w = 2 * np.pi * f
    return d.C + 2 * np.asarray(E_unlock) / (np.pi * w * A**2)


def required_amplitudes(d, C=None, freqs=None, amp=None):
    """Voltage amplitude per channel to reach the ring amplitude `amp`, driving
    channel k alone at freqs[k]. Also returns current amplitude and shaft-speed ripple."""
    freqs = d.drive_freqs if freqs is None else np.asarray(freqs)
    A = d.amp_target if amp is None else amp
    V, I, W = [], [], []
    for k in range(d.n_ch):
        om, phi, cur = frf(d, [freqs[k]], C)
        a = A / abs(phi[0, k])
        V.append(a)
        I.append(abs(cur[0]) * a)
        W.append(abs(om[0]) * a)
    return np.array(V), np.array(I), np.array(W)


def state_matrix(d, C=None):
    """Linear state matrix for x = [i, w, phi_0..n-1, dphi_0..n-1] (requires L > 0)."""
    C = d.C if C is None else np.asarray(C)
    n = d.n_ch
    A = np.zeros((2 + 2 * n, 2 + 2 * n))
    A[0, 0] = -d.R / d.L
    A[0, 1] = -d.Ke * d.N / d.L
    A[1, 0] = d.eta_gear * d.N * d.Kt / d.J_shaft
    A[1, 2:2 + n] = d.K / d.J_shaft
    A[1, 2 + n:] = C / d.J_shaft
    for k in range(n):
        A[2 + k, 2 + n + k] = 1.0
        row = 2 + n + k
        A[row, :] = -A[1, :]
        A[row, 2 + k] -= d.K[k] / d.J_r[k]
        A[row, 2 + n + k] -= C[k] / d.J_r[k]
    return A


def modal_damping(d, C=None):
    """For each channel, (frequency [Hz], damping ratio) of the mode dominated by that ring."""
    A = state_matrix(d, C)
    ev, V = np.linalg.eig(A)
    n = d.n_ch
    out = []
    for k in range(n):
        part = np.abs(V[2 + k, :]) / (np.abs(V[2:2 + n, :]).sum(axis=0) + 1e-30)
        part[np.abs(ev.imag) < 1e-6] = 0
        m = np.argmax(part)
        lam = ev[m]
        out.append((abs(lam.imag) / (2 * np.pi), -lam.real / abs(lam)))
    return np.array(out)


def drive_plan(d):
    """Drive frequencies (from the control table) and voltage amplitudes.

    Returns (freqs, a_nominal, a_kick, a_hold). a_nominal is the linear estimate
    for the target amplitude with the light-load escapement loss as equivalent
    damping, computed on the *nominal* springs (the controller does not know the
    as-built ones).
    """
    ct = d.cfg["control"]
    freqs = d.drive_freqs
    K_as_built = d.K
    d.K = d.K_nominal
    try:
        C_eq = escapement_damping(d, d.E_unlock_noload, freqs=freqs)
        a, _, _ = required_amplitudes(d, C=C_eq, freqs=freqs)
    finally:
        d.K = K_as_built
    if ct.get("amp_override"):
        a = np.asarray(ct["amp_override"], dtype=float)
    kick = a * np.broadcast_to(np.asarray(ct.get("kick_factor", 1.0), float), a.shape)
    hold = a * np.broadcast_to(np.asarray(ct.get("hold_factor", 1.0), float), a.shape)
    return freqs, a, kick, hold
