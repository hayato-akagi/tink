"""Involute spur gear outlines (mm, radians) and the phase that makes two gears mesh.

A tooth k of a gear turned by angle q is centred on q + phase + 2 pi k / z. For an internal
gear the 'tooth' is the solid bump between two spaces; its outline is given as the hole
(the spaces are the shape of an external tooth on the same base circle).
"""
from __future__ import annotations

import math

import numpy as np


def inv(a):
    return math.tan(a) - a


def _outline(z, m, alpha, ra, rf, s_pitch, centre0, n_flank=10, n_arc=4, s_tip_min=0.0):
    rp = m * z / 2
    rb = rp * math.cos(alpha)
    psi = s_pitch / (2 * rp)                                   # half thickness at the pitch circle [rad]
    th = lambda r: psi + inv(alpha) - inv(math.acos(min(1.0, rb / r)))
    # the tip is pointed where th = 0: keep ra below that
    while th(ra) < 0.02 * (2 * math.pi / z) or 2 * th(ra) * ra < s_tip_min:   # s_tip_min: the tip at least this wide [mm]
        ra -= 0.005 * m
    r0 = max(rb, rf)
    rs = np.linspace(r0, ra, n_flank)
    pts = []
    for k in range(z):
        c = centre0 + 2 * math.pi * k / z
        right, left = [], []
        if rf < rb:                                              # radial flank below the base circle
            right.append((rf, c - th(rb)))
        for r in rs:
            right.append((r, c - th(r)))
        tip = [(ra, c - th(ra) + (2 * th(ra)) * t) for t in np.linspace(0, 1, n_arc)[1:-1]]
        for r in rs[::-1]:
            left.append((r, c + th(r)))
        if rf < rb:
            left.append((rf, c + th(rb)))
        # root arc to the next tooth
        a0 = c + (th(rb) if rf < rb else th(r0))
        a1 = c + 2 * math.pi / z - (th(rb) if rf < rb else th(r0))
        root = [(rf, a0 + (a1 - a0) * t) for t in np.linspace(0, 1, n_arc + 2)[1:-1]]
        for r, a in right + tip + left + root:
            pts.append((r * math.cos(a), r * math.sin(a)))
    return np.array(pts)


def external(z, m, alpha_deg=20.0, backlash=0.0, phase=0.0, x=0.0, **kw):
    """Outline of an external gear (closed polygon, CCW). x: profile shift (in modules, + outward)."""
    a = math.radians(alpha_deg)
    rp = m * z / 2
    return _outline(z, m, a, rp + m * (1 + x), rp - m * (1.25 - x), math.pi * m / 2 + 2 * x * m * math.tan(a) - backlash / 2, phase, **kw)


def internal_hole(z, m, alpha_deg=20.0, backlash=0.0, phase=0.0, x=0.0, **kw):
    """Hole of an internal gear whose solid teeth are centred on phase + 2 pi k / z.
    x: profile shift (in modules) of the external gear it meshes with; the same x here keeps the
    centre distance (the spaces widen and move out as the pinion's teeth do)."""
    a = math.radians(alpha_deg)
    rp = m * z / 2
    return _outline(z, m, a, rp + m * (1.25 + x), rp - m * (1 - x), math.pi * m / 2 + 2 * x * m * math.tan(a) + backlash / 2,
                    phase + math.pi / z, **kw)


def frac(x):
    return x - math.floor(x)


def phase_external_pair(z1, q1, z2, phi):
    """Gear 2 (external, centre in direction phi from gear 1) meshing with gear 1 (external)
    turned to q1 (tooth centres at q1 + 2 pi k / z1): the angle q2 of gear 2's teeth.
    Rolling: q2 changes by -dq1 * z1 / z2."""
    p1, p2 = 2 * math.pi / z1, 2 * math.pi / z2
    u1 = frac((phi - q1) / p1)                                  # gear 1's tooth units toward gear 2
    return phi + math.pi - p2 * (0.5 - u1)                       # gear 2 puts a space there


def phase_internal(z_g, q_g, z_r, phi):
    """Internal gear (ring) meshing with an external gear whose centre is in direction phi
    from the ring's centre and whose teeth are at q_g: the angle of the ring's teeth.
    Rolling: the ring turns by dq_g * z_g / z_r (same direction)."""
    pg, pr = 2 * math.pi / z_g, 2 * math.pi / z_r
    ug = frac((phi - q_g) / pg)
    return phi - pr * (ug - 0.5)


def phase_external_in_ring(z_r, q_r, z_g, phi):
    """External gear (centre in direction phi from the ring centre) meshing with a ring whose
    teeth are at q_r: the angle of the gear's teeth."""
    pg, pr = 2 * math.pi / z_g, 2 * math.pi / z_r
    ur = frac((phi - q_r) / pr)
    return phi - pg * (ur + 0.5)
