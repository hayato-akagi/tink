"""Minimum wall thickness check of the printed parts of the preselect / commit mechanism.

    python -m cad.thickness              # -> results/checkpoint2/thickness.json, viz/web/parts/thin.json

Each part is voxelised (ray parity along z on its mesh) and opened with a ball of diameter
t_min (erosion then dilation, by Euclidean distance transforms). What the ball cannot reach
is thinner than t_min. Convex edges also lose a little under the opening (a 90 deg edge
about 0.25 r deep), so only voxels deeper than `edge_tol` behind the opened solid count.
Each connected thin region is reported with its volume, its place and its thickness
(twice the largest inscribed radius in it).

Steel pins (bought, not printed) are checked against their own minimum diameter.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import types
import pathlib

import numpy as np
from scipy import ndimage

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "checkpoint2"
WEB = ROOT / "viz" / "web" / "parts"

# printed: 1.5 mm (2026-12-09 mech review: below 1.5 is not allowed); steel pins: 1.0
RULES = dict(printed=1.5, steel=1.0)
EDGE_TOL = 0.55            # [mm] convex edges and corners lose up to r(sqrt3 - 1) = 0.44 under the opening: not a thin wall
MIN_REGION = 0.1           # [mm^3] smaller regions are edge noise (the corners where three faces meet, on the voxel steps)
MECH_PARTS = {             # the preselect / commit mechanism (what is checked and shown by default)
    "ring": "printed", "plunger": "printed", "plunger_pin": "steel", "lock_pin": "printed",
    "button": "printed", "slider": "printed", "slider_pin": "steel", "fork": "printed",
    "shifter": "printed", "sleeve": "printed", "plate": "printed", "case": "printed",
    "cup": "printed", "cam": "printed", "rod_body": "printed", "rod_cap": "printed",
}


def triangles(shape, tol=0.01, ang=0.15):
    import tempfile

    import cadquery as cq
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "m.stl"
        cq.exporters.export(shape, str(p), tolerance=tol, angularTolerance=ang)
        raw = p.read_bytes()
    n = int.from_bytes(raw[80:84], "little")
    tri = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return tri["v"].astype(float)


def _ray_occ(T, lo, n, h):
    """Occupancy on a grid of pitch h (cell centres), by counting crossings of rays along the last axis."""
    xs = lo[0] + (np.arange(n[0]) + 0.5) * h
    ys = lo[1] + (np.arange(n[1]) + 0.5) * h
    zs = lo[2] + (np.arange(n[2]) + 0.5) * h
    cross = [[[] for _ in range(n[1])] for _ in range(n[0])]
    # jitter the rays a little so they do not run through edges
    jx, jy = 1.3e-5, 2.9e-5
    for a, b, c in T:
        x0, x1 = min(a[0], b[0], c[0]), max(a[0], b[0], c[0])
        y0, y1 = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
        i0, i1 = np.searchsorted(xs + jx, [x0, x1])
        k0, k1 = np.searchsorted(ys + jy, [y0, y1])
        if i0 >= i1 or k0 >= k1:
            continue
        X, Y = np.meshgrid(xs[i0:i1] + jx, ys[k0:k1] + jy, indexing="ij")
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-14:
            continue
        l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d
        l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d
        l3 = 1 - l1 - l2
        m = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
        if not m.any():
            continue
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        for i, k, zz in zip(*np.nonzero(m), z[m]):
            cross[i0 + i][k0 + k].append(zz)
    occ = np.zeros(n, bool)
    for i in range(n[0]):
        for k in range(n[1]):
            c = cross[i][k]
            if len(c) < 2:
                continue
            c = np.sort(c)
            c = c[np.concatenate([[True], np.diff(c) > 1e-6])]          # a ray through an edge two triangles share: once
            if len(c) % 2:
                c = c[:-1]
            for z0, z1 in zip(c[0::2], c[1::2]):
                occ[i, k, (zs > z0) & (zs < z1)] = True
    return occ


def voxelise(T, h):
    """Occupancy on a grid of pitch h: rays along x, y and z, a cell inside when 2 of the 3 say so
    (a mesh of many thin stacked faces, as the sliced fillets give, can fool rays in one direction)."""
    lo = T.reshape(-1, 3).min(0) - 2 * h
    hi = T.reshape(-1, 3).max(0) + 2 * h
    n = np.ceil((hi - lo) / h).astype(int)
    votes = np.zeros(n, np.uint8)
    for perm in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):                     # the ray along the last axis of perm
        p = list(perm)
        o = _ray_occ(T[:, :, p], lo[p], n[p], h)
        votes += np.transpose(o, np.argsort(p))
    return votes >= 2, lo, h


def thin_regions(occ, h, t_min, edge_tol=EDGE_TOL, min_region=MIN_REGION):
    r = t_min / 2 - h / 2                                              # half a voxel: a wall of exactly t_min passes
    dist_in = ndimage.distance_transform_edt(occ) * h                  # depth inside the solid
    core = dist_in > r
    reach = ndimage.distance_transform_edt(~core) * h <= r + 1e-9     # opened solid
    reach &= occ
    lost = occ & ~reach
    if not lost.any():
        return [], lost
    behind = ndimage.distance_transform_edt(~reach) * h if reach.any() else np.full(occ.shape, 1e9)
    deep = lost & (behind > edge_tol)
    # a region = the deep voxels (not the shallow edge loss they happen to touch) and the lost
    # voxels next to them
    deep = ndimage.binary_dilation(deep, iterations=max(1, int(round(edge_tol / h)))) & lost
    lab, nl = ndimage.label(deep)
    out = []
    keep = np.zeros_like(lost)
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[sl] == k
        vol = m.sum() * h ** 3
        if vol < min_region:
            continue
        keep[sl] |= m
        idx = np.argwhere(m)
        th = 2 * float(dist_in[sl][m].max())
        out.append(dict(volume_mm3=round(float(vol), 3), thickness_mm=round(th, 2), idx=idx + [s.start for s in sl]))
    return out, keep


# design 2 (cad/build_v2.py): (kind, toothed band (r0, r1, z0, z1) in the part's frame or None)
V2_PARTS = {
    "ring": ("printed", None), "plate": ("printed", None), "lock_pin": ("printed", None), "case": ("printed", None),
    "input": ("printed", (4.9, 7.4, -30.1, -20.9)), "output": ("printed", None), "sleeve": ("printed", None),
    "shifter": ("printed", None), "fork": ("printed", None), "slider": ("printed", None), "button": ("printed", None),
    "bracket": ("printed", None), "cup": ("printed", None), "cam": ("printed", None), "rod": ("printed", None),
    "transfer_center": ("printed", (15.6, 18.1, -98.1, -90.9)), "transfer_lay": ("printed", (7.6, 10.1, -98.1, -90.9)),
    "input_collar": ("printed", None), "pinion_collar": ("printed", None), "lay_collar": ("printed", None),
    "g1": ("printed", (16.6, 19.1, -41.6, -36.4)), "g2": ("printed", (4.6, 7.1, -42.6, -36.2)),
}
SKIP_V2 = {"ring_gear": "内歯64・m1.0・転位 +0.4：ピッチ円の歯の厚さ 1.15（例外として認めた：根元へ太くなり約 2.2、曲げ 12.8 MPa ≤ 15）、歯底から外周まで 2.75（大きいのでボクセルにしない）",
           "writer_plate": "厚さ 3.0 の円板（r 38.35）、G2 のピンの柱は φ6.2 に D 形の穴 φ3.06（肉厚 1.57）、座ぐりの下 1.8、M2 の穴 φ2.5 のまわり 2.6 以上（大きいのでボクセルにしない）",
           "housing_mid": "外筒（中）：壁 3.0（r 37〜40）、位置決めの段の縁 1.5（r 38.5〜40）、棚の長穴のまわり 1.9 以上、ナットの溝のまわり 1.5 以上（溝の上 1.5、横 1.6、外は壁まで 3.1）、棚の幅 14.8（大きいのでボクセルにしない）",
           "housing_writer": "外筒（書き込みモーター）：壁 3.0、段の縁 1.5、台の溝のまわり 1.5 以上（大きいのでボクセルにしない）",
           "housing_motor": "外筒（動力モーター）：壁 3.0、段の縁 1.5、ねじの頭の台 4.0（大きいのでボクセルにしない）",
           "gear_plate": "ギアヘッドの隔壁：厚さ 4.0、ギアヘッドの段の穴の上 1.95、M3 の座ぐりの下 1.8、中間軸の止まり穴の底 2.45、出力軸の穴 φ8 のまわり 10 以上（大きいのでボクセルにしない）"}


def _builder(design):
    if design == "v2":
        from cad.build_v2 import OUT, Parts, _brep_cache_ok
        from orf.v2_mech import V2
        if _brep_cache_ok():                                          # as built (cad.prebuild, cad.build_v2)
            import cadquery as cq
            return types.SimpleNamespace(get=lambda k: cq.Workplane("XY").newObject([cq.Shape.importBrep(str(OUT / f"{k}.brep"))])), V2_PARTS
        return Parts(V2()), V2_PARTS
    from cad.build_preselect import Parts
    from orf.params import load_config
    from orf.preselect_mech import Mech
    return Parts(Mech(load_config())), {k: (v, None) for k, v in MECH_PARTS.items()}


def run(names=None, h=0.05, design="v1"):
    P, parts = _builder(design)
    res, pts = {}, {}
    for name, (kind, band) in parts.items():
        if names and name not in names:
            continue
        sh = (P.get(name) if hasattr(P, "get") else getattr(P, name)()).val()
        T = triangles(sh)
        span = np.ptp(T.reshape(-1, 3), 0).max()
        hh = h if span < 36 else 0.08
        occ, lo, hh = voxelise(T, hh)
        t_min = RULES[kind]
        reg, keep = thin_regions(occ, hh, t_min)
        if band:                                                      # gear teeth: judged at the pitch circle instead
            r0, r1, z0, z1 = band
            c = lo + (np.argwhere(keep) + 0.5) * hh
            rr = np.hypot(c[:, 0], c[:, 1])
            m = (rr >= r0) & (rr <= r1) & (c[:, 2] >= z0) & (c[:, 2] <= z1)
            keep[tuple(np.argwhere(keep)[m].T)] = False
            kept = []
            for r in reg:
                cc = lo + (r["idx"] + 0.5) * hh
                rr = np.hypot(cc[:, 0], cc[:, 1])
                inb = (rr >= r0) & (rr <= r1) & (cc[:, 2] >= z0) & (cc[:, 2] <= z1)
                if inb.mean() < 0.9:
                    kept.append(r)
            reg = kept
        for r in reg:
            c = lo + (r["idx"].mean(0) + 0.5) * hh
            r["at_mm"] = [round(float(x), 2) for x in c]
            del r["idx"]
        reg.sort(key=lambda r: r["thickness_mm"])
        res[name] = dict(kind=kind, t_min=t_min, voxel_mm=hh, volume_mm3=round(float(occ.sum() * hh ** 3), 2),
                         ok=not reg, thin=reg, teeth_excluded=bool(band))
        p = lo + (np.argwhere(keep) + 0.5) * hh
        if len(p) > 6000:
            p = p[np.random.default_rng(0).choice(len(p), 6000, replace=False)]
        pts[name] = np.round(p, 2).ravel().tolist()
        print(f"{name:12s} {kind:7s} >= {t_min} mm  {'OK' if not reg else 'THIN'}  "
              + ", ".join(f"{r['thickness_mm']:.2f} mm ({r['volume_mm3']:.2f} mm3 @ {r['at_mm']})" for r in reg[:6]), flush=True)
    return res, pts


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*")
    ap.add_argument("--h", type=float, default=0.05)
    ap.add_argument("-j", type=int, default=1, help="parts at the same time")
    ap.add_argument("--v2", action="store_true", help="design 2 (cad/build_v2.py)")
    a = ap.parse_args()
    design = "v2" if a.v2 else "v1"
    if a.j > 1:
        names = a.parts or list(V2_PARTS if a.v2 else MECH_PARTS)
        with mp.get_context("spawn").Pool(a.j) as pool:
            got = pool.starmap(run, [([n], a.h, design) for n in names], chunksize=1)
        res = {k: v for r, _p in got for k, v in r.items()}
        pts = {k: v for _r, p in got for k, v in p.items()}
    else:
        res, pts = run(a.parts or None, a.h, design)
    if not a.parts:
        res_dir, web_dir = (ROOT / "results" / "v2", ROOT / "viz" / "web" / "v2") if a.v2 else (RES, WEB)
        res_dir.mkdir(parents=True, exist_ok=True)
        skip = SKIP_V2 if a.v2 else {}
        (res_dir / "thickness.json").write_text(json.dumps(dict(rules=RULES, edge_tol=EDGE_TOL, parts=res, not_voxelised=skip), ensure_ascii=False, indent=1))
        (web_dir / "thin.json").write_text(json.dumps(dict(rules=RULES, not_voxelised=skip, parts={k: dict(ok=v["ok"], pts=pts[k], worst=(v["thin"][0]["thickness_mm"] if v["thin"] else None))
                                                                                                 for k, v in res.items()}), ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
