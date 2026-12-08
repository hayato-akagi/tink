"""Strand polylines from the MuJoCo model (the exact path: straight pieces between eyelets and
tangent points, arcs on the pulleys and notch corners), and the finger's body poses. Used by the
simulation's recorder, cad/build_finger.py (channels and the check) and the finger viewer."""
from __future__ import annotations

import math

import mujoco
import numpy as np

FINGER_BODIES = ["world", "yoke", "prox", "mid", "dist"]
JOINTS = ["ABD", "MCP", "PIP", "DIP"]


def finger_model(cfg):
    from .mjcf import build
    xml, meta = build(cfg)
    M = mujoco.MjModel.from_xml_string(xml)
    return M, mujoco.MjData(M)


def set_q(M, D, q_deg: dict):
    D.qpos[:] = 0
    for n, v in q_deg.items():
        D.qpos[M.jnt_qposadr[M.joint(n).id]] = math.radians(v)
    mujoco.mj_forward(M, D)


def polyline(M, D, i, step_deg=5.0):
    """Tendon i as a polyline (world, m): wrap points with the arcs on wrapping geoms filled in."""
    a, n = D.ten_wrapadr[i], D.ten_wrapnum[i]
    P = D.wrap_xpos.reshape(-1, 3)[a:a + n]                 # (nwrap, 6) / (nwrap, 2) buffers hold 2 points per row
    O = D.wrap_obj.ravel()[a:a + n]
    out = [P[0]]
    for k in range(1, n):
        g = O[k]
        if g >= 0 and O[k - 1] == g:                      # arc on geom g from P[k-1] to P[k]
            C = D.geom_xpos[g]
            ax = D.geom_xmat[g].reshape(3, 3)[:, 2]
            v1, v2 = P[k - 1] - C, P[k] - C
            h1, h2 = v1 @ ax, v2 @ ax
            w1, w2 = v1 - h1 * ax, v2 - h2 * ax
            r = np.linalg.norm(w1)
            e1 = w1 / r
            e2 = np.cross(ax, e1)
            t2 = math.atan2(w2 @ e2, w2 @ e1)
            m = max(1, int(abs(math.degrees(t2)) / step_deg))
            for s in np.linspace(0, 1, m + 1)[1:-1]:
                t = s * t2
                out.append(C + (h1 + s * (h2 - h1)) * ax + r * (math.cos(t) * e1 + math.sin(t) * e2))
        out.append(P[k])
    return np.array(out)


def body_poses(M, D, names=FINGER_BODIES):
    """{body: (pos [mm], 3x3 rotation)} in the world frame."""
    return {n: (D.xpos[M.body(n).id] * 1e3, D.xmat[M.body(n).id].reshape(3, 3).copy()) for n in names}
