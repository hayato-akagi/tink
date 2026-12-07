"""2D outlines for the viewer (extruded in the browser). Units: m.
Points are (y, z) in the cross-section of the forearm, in the body's own frame.
"""
from __future__ import annotations

import math

import contourpy
import numpy as np

from .geneva import Geneva
from .writer import Cam


def circle(r, n=64, c=(0.0, 0.0)):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)


def gear(z: int, m: float, internal: bool = False, phase: float = 0.0) -> np.ndarray:
    """Simple trapezoidal teeth (enough to see the rotation). External: the
    outline; internal: the toothed inner edge (use as a hole)."""
    rp = m * z / 2
    ra, rf = (rp - m, rp + 1.25 * m) if internal else (rp + m, rp - 1.25 * m)
    pts = []
    for k in range(z):
        a0 = phase + 2 * math.pi * k / z
        p = 2 * math.pi / z
        for frac, r in ((0.0, rf), (0.18, rf), (0.32, ra), (0.68, ra), (0.82, rf)):
            a = a0 + frac * p
            pts.append((r * math.cos(a), r * math.sin(a)))
    return np.array(pts)


def star(G: Geneva, scale: float = 1e-3, rot_deg: float = 0.0, bore: float = 1.6) -> tuple[np.ndarray, list]:
    """Outline of the Geneva star (mm in G, returned in m), rotated so that the
    driver is at rot_deg."""
    g = np.arange(-G.b - 1, G.b + 1, 0.04)
    X, Y = np.meshgrid(g, g)
    F = G.star_inside(X, Y).astype(float)
    lines = contourpy.contour_generator(X, Y, F).lines(0.5)
    out = max(lines, key=len)
    out = out[:: max(1, len(out) // 500)]
    a = math.radians(rot_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (out @ R.T) * scale, [circle(bore * scale, 24)]


def cam(c: Cam, scale: float = 1e-3, n: int = 180) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    r = (c.r_base + c.y(t)) * scale
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)


def wedge(r, a0, a1, n=48):
    """Disc minus the sector (a0, a1) [rad] (a lock disc with its relief)."""
    t = np.linspace(a1, a0 + 2 * math.pi, n)
    return np.vstack([[0.0, 0.0], np.stack([r * np.cos(t), r * np.sin(t)], 1)])


def annulus(r_out, r_in, n=72):
    return circle(r_out, n), [circle(r_in, n)[::-1]]


def valley_ring(r_out, depth, centers_deg, valley_deg, n=720):
    """Outer edge of the commit ring: a valley in front of each module, reached when
    the ring has turned by valley_deg = (start, bottom from, bottom to, end) [deg].
    The ring turns +; the part of the ring under a module at angle a after a turn d
    was at a - d. Use with a circle(r_in) hole."""
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    v0, v1, v2, v3 = valley_deg
    r = np.full(n, r_out)
    for c in centers_deg:
        d = np.degrees(np.angle(np.exp(1j * (math.radians(c) - t))))      # turn that brings t under c
        h = np.clip(np.minimum((d - v0) / (v1 - v0), (v3 - d) / (v3 - v2)), 0, 1)
        r = np.minimum(r, r_out - depth * h)
    return np.stack([r * np.cos(t), r * np.sin(t)], 1)
