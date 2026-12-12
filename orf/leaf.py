"""Steel leaf springs of design 2 (案2), as beams.

- C spring (preselect): a flat strip bent to an open ring (mid radius R, radial width w, thickness t,
  arc angle phi) lying across the module axis. One end is held by the preselect slider, the other
  by the fork; they move apart along the module axis (out of the ring's plane). Out-of-plane
  bending plus torsion: a 3D frame of straight beam elements (Euler-Bernoulli + St Venant torsion).
- straight leaf (commit ring's return): a cantilever on edge.

Units: mm, N, MPa.
"""
from __future__ import annotations

import math

import numpy as np


def _beam_k(L, E, G, A, Iy, Iz, J):
    """12x12 stiffness of a straight 3D beam in its own frame (x along it)."""
    k = np.zeros((12, 12))
    EA, GJ = E * A / L, G * J / L
    k[0, 0] = k[6, 6] = EA
    k[0, 6] = k[6, 0] = -EA
    k[3, 3] = k[9, 9] = GJ
    k[3, 9] = k[9, 3] = -GJ
    for (v, th, I, s) in ((1, 5, Iz, 1), (2, 4, Iy, -1)):   # v-theta pairs: (uy, rz) about z, (uz, ry) about y
        a = E * I / L ** 3
        idx = [v, th, v + 6, th + 6]
        m = a * np.array([[12, 6 * L * s, -12, 6 * L * s],
                          [6 * L * s, 4 * L * L, -6 * L * s, 2 * L * L],
                          [-12, -6 * L * s, 12, -6 * L * s],
                          [6 * L * s, 2 * L * L, -6 * L * s, 4 * L * L]])
        for i in range(4):
            for j in range(4):
                k[idx[i], idx[j]] += m[i, j]
    return k


class CSpring:
    """Open ring in the xy plane, centre at the origin, from angle a0 (held, clamped) through
    -phi (clockwise) to the tip; the tip is pushed along z (its rotations free)."""

    def __init__(self, R, w, t, phi_deg, E=193e3, G=74e3, n=72):
        self.R, self.w, self.t, self.phi = R, w, t, math.radians(phi_deg)
        self.E, self.G, self.n = E, G, n
        self.A = w * t
        self.Iy = w * t ** 3 / 12           # out of plane (weak)
        self.Iz = t * w ** 3 / 12           # in plane
        self.J = w * t ** 3 / 3 * (1 - 0.63 * t / w)
        s = np.linspace(0, self.phi, n + 1)
        self.s = s
        self.P = np.stack([R * np.cos(-s), R * np.sin(-s), 0 * s], 1)   # node 0 = clamp, node n = tip
        self._solve()

    def _solve(self):
        n = self.n
        K = np.zeros((6 * (n + 1), 6 * (n + 1)))
        self.T = []
        for e in range(n):
            p, q = self.P[e], self.P[e + 1]
            d = q - p
            L = np.linalg.norm(d)
            ex = d / L
            ez = np.array([0, 0, 1.0])
            ey = np.cross(ez, ex)
            r = np.stack([ex, ey, ez])                  # rows: local axes
            Tm = np.kron(np.eye(4), r)
            ke = _beam_k(L, self.E, self.G, self.A, self.Iy, self.Iz, self.J)
            idx = np.r_[6 * e:6 * e + 12]
            K[np.ix_(idx, idx)] += Tm.T @ ke @ Tm
            self.T.append((Tm, ke, L))
        free = np.r_[6:6 * (n + 1)]
        f = np.zeros(6 * (n + 1))
        f[6 * n + 2] = 1.0                               # unit force along z at the tip
        u = np.zeros(6 * (n + 1))
        u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
        self.u1 = u
        self.k = 1.0 / u[6 * n + 2]                      # N/mm
        # stress per unit tip force: bending about the weak axis and torsion, per element end
        s_vm = []
        for e, (Tm, ke, L) in enumerate(self.T):
            ul = Tm @ u[6 * e:6 * e + 12]
            fl = ke @ ul
            for end in (0, 6):
                Mx, My = fl[end + 3], fl[end + 4]
                sig = abs(My) / (self.w * self.t ** 2 / 6)
                tau = abs(Mx) * self.t / self.J
                s_vm.append(math.sqrt(sig ** 2 + 3 * tau ** 2))
        self.svm1 = max(s_vm)                            # MPa per N at the tip
        self.shape = u[2::6] / u[6 * n + 2]              # z of every node per unit tip lift (0 at the clamp, 1 at the tip)

    def force(self, d):
        return self.k * d

    def stress(self, d):
        return self.svm1 * self.k * d


class Leaf:
    """Straight cantilever: length L, width b, thickness t, tip deflection d."""

    def __init__(self, L, b, t, E=193e3):
        self.L, self.b, self.t, self.E = L, b, t, E
        self.k = 3 * E * (b * t ** 3 / 12) / L ** 3

    def force(self, d):
        return self.k * d

    def stress(self, d):
        return 3 * self.E * self.t * d / (2 * self.L ** 2)
