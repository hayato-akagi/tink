"""External Geneva drive (n slots), in its own frame: star centre at the origin,
driver centre at (C, 0). Lengths in mm, angles in rad.

Driver angle theta: theta = 0 when the pin points at the star centre; the pin is
at (C - a cos(theta), a sin(theta)). The pin is in a slot for |theta| <= pi/2 - pi/n.
Star angle psi: 0 before the index (concave arc facing the driver, slots at
+-pi/n), 2 pi / n after it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Geneva:
    n: int
    C: float
    d_pin: float
    w_slot: float
    r_lock: float
    R_concave: float

    @classmethod
    def from_config(cls, g: dict, concave: float | None = None) -> "Geneva":
        return cls(n=g["slots"], C=g["center_distance"], d_pin=g["pin_diameter"],
                   w_slot=g["slot_width"], r_lock=g["lock_radius"],
                   R_concave=concave if concave is not None else g["lock_concave_radius"])

    # ---- basic dimensions
    @property
    def a(self) -> float:          # pin circle radius
        return self.C * math.sin(math.pi / self.n)

    @property
    def b(self) -> float:          # star radius (pin enters the slot at this radius)
        return self.C * math.cos(math.pi / self.n)

    @property
    def half_window(self) -> float:
        return math.pi / 2 - math.pi / self.n

    @property
    def slot_inner(self) -> float:
        """Closest approach of the pin centre to the star centre."""
        return self.C - self.a

    @property
    def slot_bottom(self) -> float:
        """Radius of the bottom of the slot (material starts here): the free radius at the star centre."""
        return self.slot_inner - self.w_slot / 2

    # ---- kinematics
    def star_angle(self, theta):
        """Star angle psi for driver angle theta (any real; one index per driver revolution)."""
        theta = np.asarray(theta, float)
        k = np.floor((theta + math.pi) / (2 * math.pi))           # completed revolutions
        t = theta - 2 * math.pi * k                                # in [-pi, pi)
        step = 2 * math.pi / self.n
        phi = np.arctan2(self.a * np.sin(t), self.C - self.a * np.cos(t))
        inside = np.abs(t) <= self.half_window
        psi = np.where(inside, phi + math.pi / self.n, np.where(t > 0, step, 0.0))
        return psi + k * step

    def ratios(self, m: int = 20001):
        """Max |dpsi/dtheta| and |d2psi/dtheta2| (per unit driver speed)."""
        t = np.linspace(-self.half_window, self.half_window, m)
        psi = self.star_angle(t)
        d1 = np.gradient(psi, t)
        d2 = np.gradient(d1, t)
        return float(np.max(np.abs(d1))), float(np.max(np.abs(d2[5:-5])))

    # ---- star outline (star frame, psi = 0)
    def star_inside(self, x, y):
        x = np.asarray(x, float); y = np.asarray(y, float)
        r = np.hypot(x, y)
        ok = r <= self.b
        for k in range(self.n):
            s = math.pi / self.n + 2 * math.pi * k / self.n         # slot directions
            u = x * math.cos(s) + y * math.sin(s)
            v = -x * math.sin(s) + y * math.cos(s)
            in_slot = ((np.abs(v) <= self.w_slot / 2) & (u >= self.slot_inner)) | \
                      (np.hypot(u - self.slot_inner, v) <= self.w_slot / 2)
            ok &= ~in_slot
            c = 2 * math.pi * k / self.n                             # concave arcs face the driver at psi = 0
            ok &= np.hypot(x - self.C * math.cos(c), y - self.C * math.sin(c)) >= self.R_concave
        return ok

    def star_boundary(self, res: float = 0.05) -> np.ndarray:
        """Points on the star boundary (for drawing and contact checks), star frame."""
        g = np.arange(-self.b - 1, self.b + 1, res)
        X, Y = np.meshgrid(g, g)
        inside = self.star_inside(X, Y)
        edge = inside & ~(np.roll(inside, 1, 0) & np.roll(inside, -1, 0) &
                          np.roll(inside, 1, 1) & np.roll(inside, -1, 1))
        return np.stack([X[edge], Y[edge]], 1)

    # ---- locking
    def _concave_arc(self, m: int = 2001) -> np.ndarray:
        """Star material along the concave arc facing the driver (star frame)."""
        t = np.linspace(math.pi / 2, 3 * math.pi / 2, m)
        P = np.stack([self.C + self.R_concave * np.cos(t), self.R_concave * np.sin(t)], 1)
        nrm = P - np.array([self.C, 0.0])
        Q = P + 0.02 * nrm / np.linalg.norm(nrm, axis=1)[:, None]   # just inside the material
        return P[self.star_inside(Q[:, 0], Q[:, 1])]

    def arc_half_angle(self) -> float:
        """Half angle of the concave arc as seen from the driver centre."""
        P = self._concave_arc()
        ang = np.arctan2(P[:, 1], P[:, 0] - self.C)
        return float(np.max(np.abs(np.pi - np.abs(ang))))

    def lock_play(self) -> float:
        """Star rotation (rad, +-) allowed by the gap between lock disc and concave arc."""
        P = self._concave_arc()

        def min_dist(d):
            c, s = math.cos(d), math.sin(d)
            Q = P @ np.array([[c, s], [-s, c]])
            return np.min(np.hypot(Q[:, 0] - self.C, Q[:, 1])) - self.r_lock

        lo, hi = 0.0, 0.3
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if min_dist(mid) > 0:
                lo = mid
            else:
                hi = mid
        return lo

    def relief(self, clearance: float | None = None, m: int = 721):
        """Relief the lock disc needs so that the star can turn during the index.

        For each driver angle in the index window, star material that comes
        closer than r_lock + clearance (default: half the lock gap) to the driver
        centre must lie in the relief sector, centred on the pin direction.
        Returns (relief half angle [rad], fraction of a revolution in which the
        disc covers the whole concave arc, allowed error of the driver's rest
        angle about theta = pi [rad]).
        """
        if clearance is None:
            clearance = 0.5 * (self.R_concave - self.r_lock)
        B = self.star_boundary(0.04)
        need = 0.0
        for t in np.linspace(-self.half_window, self.half_window, m):
            psi = float(self.star_angle(t))
            c, s = math.cos(psi), math.sin(psi)
            Q = B @ np.array([[c, s], [-s, c]])                     # star -> global
            dx, dy = Q[:, 0] - self.C, Q[:, 1]
            close = np.hypot(dx, dy) < self.r_lock + clearance
            if not np.any(close):
                continue
            ang = np.arctan2(dy[close], dx[close])                  # global direction from the driver centre
            pin_dir = math.atan2(self.a * math.sin(t), -self.a * math.cos(t))
            rel = np.angle(np.exp(1j * (ang - pin_dir)))
            need = max(need, float(np.max(np.abs(rel))))
        alpha = self.arc_half_angle()
        # the disc covers the whole arc while the relief does not overlap it: |theta| >= need + alpha
        lock_from = need + alpha
        frac = 1 - 2 * lock_from / (2 * math.pi)
        return need, frac, math.pi - lock_from
