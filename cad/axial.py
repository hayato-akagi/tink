"""How far each part on a shaft can slide along it, and what stops it.

Every moving part is moved alone along the forearm axis (z), at the first frame of the demo (all clutches off),
until it meets another part. A part that meets nothing within REACH is held by friction only.
The parts' meshes (cad/out/v2/*.stl) are cut into columns on a GRID in x, y; a gap is exact in z.
Results: results/v2/axial.json.   python -m cad.axial [-j N] [part ...]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from cad.build_v2 import OUT, RES
from orf.v2_mech import V2, Timeline, instance_list, poses

REACH, GRID, NMIN = 6.0, 0.1, 8            # [mm] how far to look, column spacing; a contact is at least NMIN columns
# parts that move as one (pressed, glued, screwed)
WITH = {"g1": ["oneway_a"], "g2": ["oneway_c"], "cam": ["oneway_b"], "coupling": ["wshaft"], "input_0": []}
BODIES = ["cup", "cam", "rod", "g1", "g2", "coupling", "ring", "ringgear", "input_0", "pinion", "layshaft", "tr_lay", "tr_center",
          "output_0", "sleeve_0", "shifter_0", "fork_0", "slider_0", "button_0", "lockpin_0", "icollar_0", "laycollar", "pincollar"]
_W = {}


def load_stl(p):
    b = p.read_bytes()
    if b[:5] == b"solid" and b"facet" in b[:300]:
        return np.array([ln.split()[1:4] for ln in b.decode().splitlines() if "vertex" in ln], float).reshape(-1, 3, 3)
    return np.frombuffer(b[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))["v"].astype(float)


def columns(name):
    """Crossings of the part with the vertical grid lines: (cell ids sorted, z low, z high) of its solid intervals."""
    if name in _W["col"]:
        return _W["col"][name]
    x, y, z, rz = _W["P"][name]
    T = _W["mesh"].setdefault(_W["part"][name], load_stl(OUT / f"{_W['part'][name]}.stl"))
    c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    T = np.stack([c * T[..., 0] - s * T[..., 1] + x, s * T[..., 0] + c * T[..., 1] + y, T[..., 2] + z], -1)
    ids, zs = [], []
    ox, oy = 0.0131, 0.0277                                       # off the parts' symmetry planes
    D = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0])
    lo = np.ceil((T[..., :2].min(1) - (ox, oy)) / GRID).astype(int)
    hi = np.floor((T[..., :2].max(1) - (ox, oy)) / GRID).astype(int)
    for k in np.flatnonzero((np.abs(D) > 1e-12) & (hi >= lo).all(1)):
        gx = np.arange(lo[k, 0], hi[k, 0] + 1)
        gy = np.arange(lo[k, 1], hi[k, 1] + 1)
        X, Y = gx[:, None] * GRID + ox, gy[None, :] * GRID + oy
        a, b, d = T[k]
        u = ((X - a[0]) * (d[1] - a[1]) - (Y - a[1]) * (d[0] - a[0])) / D[k]
        v = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / D[k]
        m = (u >= 0) & (v >= 0) & (u + v <= 1)
        if m.any():
            i, j = np.nonzero(m)
            ids.append((gx[i] + 2000) * 4000 + gy[j] + 2000)
            zs.append((a[2] + u * (b[2] - a[2]) + v * (d[2] - a[2]))[m])
    ids, zs = np.concatenate(ids), np.concatenate(zs)
    o = np.lexsort((zs, ids))
    ids, zs = ids[o], zs[o]
    st = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    n = np.diff(np.r_[st, len(ids)])
    keep = np.repeat(n % 2 == 0, n)                                # a line through an edge: skipped
    ids, zs = ids[keep], zs[keep]
    _W["col"][name] = r = (ids[::2], zs[::2], zs[1::2])
    return r


def gap(A, B):
    """Over columns both have: the smallest free height above A's intervals to B's (nmin-th smallest: not a stray column)."""
    ia, _a0, a1 = A
    ib, b0, _b1 = B
    n = np.searchsorted(ib, ia, "right") - np.searchsorted(ib, ia, "left")
    if not n.any():
        return None
    s = np.searchsorted(ib, ia, "left")
    k = np.repeat(np.arange(len(ia)), n)
    off = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
    g = b0[s[k] + off] - a1[k]
    g = np.sort(g[g > -0.06])                                       # below: the interval under A's
    return float(g[NMIN - 1]) if len(g) >= NMIN else None


def _init(P0, part):
    _W.update(P=P0, part=part, mesh={}, col={})


def slide(body):
    P = _W["P"]
    grp = [body] + WITH.get(body, [])
    neg = lambda c: (c[0], -c[2], -c[1])
    up, dn = {}, {}
    for n in P:
        if n in grp:
            continue
        for g in grp:
            for out, f in ((up, lambda c: c), (dn, neg)):
                d = gap(f(columns(g)), f(columns(n)))
                if d is not None and d <= REACH:
                    out[n] = min(out.get(n, 99.0), round(d, 2))
    s = lambda q: sorted(q.items(), key=lambda t: t[1])[:3]
    return body, s(up), s(dn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=10)
    ap.add_argument("bodies", nargs="*")
    a = ap.parse_args()
    V = V2()
    P0 = poses(V, Timeline(V).run()[0])
    part = {n: p for n, p, *_ in instance_list(V)}
    P0 = {n: v for n, v in P0.items() if part[n] not in ("rod_spring", "c_spring", "ring_leaf") and n[-2:] not in ("_1", "_3")}
    names = a.bodies or BODIES
    with mp.get_context("spawn").Pool(min(a.j, len(names)), initializer=_init, initargs=(P0, part)) as pool:
        res = {b: (u, d) for b, u, d in pool.imap_unordered(slide, names, chunksize=1)}
    out = {}
    for b in names:
        u, d = res[b]
        out[b] = dict(up=u, down=d, held=bool(u and d))
        t = lambda q: ", ".join(f"{n} {g:.2f}" for n, g in q) or "NOTHING"
        print(f"{b:10s} +z {t(u):52s} -z {t(d)}")
    if not a.bodies:
        (RES / "axial.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
