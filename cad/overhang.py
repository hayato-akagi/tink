"""Overhangs of the printed parts in their build direction: bridges (held at both ends) are fine, cantilevers want a
rib or a 45-degree slope under them (3D-print person, 2026-12-30).

  python -m cad.overhang                 every printed part, in its build direction -> results/v2/overhang.json
  python -m cad.overhang --all cup       every one of the six axis directions, to choose one
Reads the STLs in cad/out. Each layer (0.2 mm) is compared with the one below: what
sticks out by more than 45 degrees is a bridge where the layer below holds it on two opposite sides, a cantilever otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIRS = {"+z": (0, 0, 1), "-z": (0, 0, -1), "+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0)}
LAYER, PX, REACH = 0.2, 0.1, 0.8     # layer, raster, the cantilever that is let pass [mm]


def frame(d):
    """Rows: a right-handed frame whose third axis is the build direction d."""
    w = np.array(d, float)
    u = np.array([0, 1.0, 0]) if abs(w[0]) > 0.5 else np.array([1.0, 0, 0])
    return np.array([u, np.cross(w, u), w])


def section(t, z, o, W, H):
    """The filled section at z as a raster: each row's crossings with the triangles, counted even-odd (small cracks in the STL do no harm)."""
    X = np.zeros((H, W + 1), bool)
    up = t[:, :, 2] > z
    lone = np.where(up.sum(1) == 1, up.argmax(1), (~up).argmax(1))     # the corner alone on its side
    i = np.arange(len(t))
    a, b, c = t[i, lone], t[i, (lone + 1) % 3], t[i, (lone + 2) % 3]
    cut = lambda p, q: p[:, :2] + ((z - p[:, 2]) / (q[:, 2] - p[:, 2]))[:, None] * (q[:, :2] - p[:, :2])
    p, q = (cut(a, b) - o) / PX - 0.5, (cut(a, c) - o) / PX - 0.5
    y0, y1 = np.ceil(np.minimum(p[:, 1], q[:, 1])).astype(int), np.ceil(np.maximum(p[:, 1], q[:, 1])).astype(int)
    n = y1 - y0
    k = np.repeat(i, n)
    y = y0[k] + np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
    x = p[k, 0] + (y - p[k, 1]) / (q[k, 1] - p[k, 1]) * (q[k, 0] - p[k, 0])
    np.logical_xor.at(X, (y, np.clip(np.ceil(x).astype(int), 0, W)), True)
    return np.logical_xor.accumulate(X, axis=1)[:, :-1]


def scan(path, d):
    from scipy import ndimage as nd
    raw = np.fromfile(path, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84)
    P = raw["v"].reshape(-1, 3).astype(float)
    A = frame(d)
    Q = P @ A.T
    tri = Q.reshape(-1, 3, 3)
    zl, zh = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
    lo, hi = Q.min(0), Q.max(0)
    o = lo[:2] - 0.5
    W, H = (np.ceil((hi[:2] - lo[:2] + 1) / PX)).astype(int)
    yy, xx = np.mgrid[-4:5, -4:5]
    grow = np.hypot(xx, yy) <= (LAYER + 0.05) / PX + 0.5            # 45 degrees and the raster's own error
    prev, out = None, []
    for k in range(int((hi[2] - lo[2]) / LAYER)):
        z = lo[2] + (k + 0.5) * LAYER
        S = section(tri[(zl <= z) & (zh > z)], z, o, W, H)
        if prev is not None:
            U = S & ~nd.binary_dilation(prev, grow)
            if U.any():
                out += pieces(S, prev, U, z, o, A, nd)
        prev = S
    return out


def pieces(S, prev, U, z, o, A, nd):
    ys, xs = np.nonzero(U)
    bridged, span = np.zeros(len(ys), bool), np.full(len(ys), np.inf)

    def ray(dx, dy):
        n = np.full(len(ys), np.inf)
        live = np.ones(len(ys), bool)
        for i in range(1, int(25 / PX)):
            if not live.any():
                break
            y, x = np.rint(ys + dy * i).astype(int), np.rint(xs + dx * i).astype(int)
            ok = live & (y >= 0) & (x >= 0) & (y < S.shape[0]) & (x < S.shape[1])
            hit = ok.copy()
            hit[ok] = prev[y[ok], x[ok]]
            n[hit] = i * PX
            go = ok & ~hit
            go[go] = S[y[go], x[go]]
            live = go
        return n
    for a in np.arange(0, 180, 15):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        t = ray(c, s) + ray(-c, -s)
        span = np.minimum(span, t)
        bridged |= np.isfinite(t)
    dist = nd.distance_transform_edt(~prev)[ys, xs] * PX if prev.any() else np.full(len(ys), 99.0)
    B = np.zeros(S.shape, bool)
    B[ys, xs] = True
    lab, n = nd.label(B, np.ones((3, 3)))
    L = lab[ys, xs]
    out = []
    for i in range(1, n + 1):
        q = L == i
        c = q & ~bridged
        reach = float(dist[c].max()) if c.any() else 0.0
        sp = float(span[q & bridged].max()) if (q & bridged).any() else 0.0
        if reach < REACH and sp < 5:
            continue
        k = c if reach >= REACH else q
        j = np.nonzero(k)[0][np.argmax(dist[k])]
        w = A.T @ np.array([xs[j] * PX + o[0], ys[j] * PX + o[1], z])
        out.append(dict(kind="cantilever" if reach >= REACH else "bridge", reach=round(reach, 1), span=round(sp, 1),
                        area=round(float(k.sum()) * PX * PX, 1), at=[round(float(v), 1) for v in w]))
    return out


def job(a):
    name, dn, base = a
    from cad.fem import stl_of
    try:
        return name, dn, scan(stl_of(name, base), DIRS[dn])
    except Exception as ex:                                            # noqa: BLE001
        return name, dn, repr(ex)


def main():
    from cad.export_print import BUILD_DIR, FINGER_PRINTED, V2_PRINTED
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dir")
    ap.add_argument("-j", type=int, default=6)
    a = ap.parse_args()
    names = a.parts or [*V2_PRINTED, *FINGER_PRINTED]
    jobs = [(n, d, a.dir) for n in names for d in (DIRS if a.all else [BUILD_DIR[n]])]
    res = {}
    with mp.get_context("spawn").Pool(min(a.j, len(jobs))) as pool:
        for n, d, r in pool.imap(job, jobs):
            if isinstance(r, str):
                print(n, d, r)
                continue
            c = sorted((q for q in r if q["kind"] == "cantilever"), key=lambda q: -q["area"])
            b = [q["span"] for q in r if q["kind"] == "bridge"]
            print(f"{n:16s} {d}  cantilevers {len(c):3d}  area {sum(q['area'] for q in c):7.1f}  reach {max([q['reach'] for q in c], default=0):4.1f}  longest bridge {max(b, default=0):4.1f}  "
                  + "; ".join(f"{q['at']} {q['reach']} mm {q['area']} mm2" for q in c[:0 if a.all else 6]), flush=True)
            res[n] = dict(build=d, cantilevers=c, longest_bridge=max(b, default=0.0))
    if not a.parts and not a.all:
        (ROOT / "results" / "v2" / "overhang.json").write_text(json.dumps(dict(layer=LAYER, reach=REACH, parts=res), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
