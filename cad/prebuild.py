"""Build the parts in parallel and keep them in cad/out/v2 (brep and stl), where build_v2, axial and the others pick them up.

python -m cad.prebuild [-j N] [part ...]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")          # the workers share the cores

SLOW = ("g2", "ring", "plate", "cup", "g1")


def one(k):
    import cadquery as cq

    from cad.build_v2 import OUT, Parts, V2, save_breps
    t = time.time()
    w = Parts(V2()).get(k)
    save_breps({k: w})
    cq.exporters.export(w, str(OUT / f"{k}.stl"), tolerance=0.02, angularTolerance=0.2)          # as build_v2 writes it
    return k, time.time() - t


def main():
    from cad.build_v2 import PART_NAMES
    ap = argparse.ArgumentParser()
    ap.add_argument("-j", type=int, default=12)
    ap.add_argument("parts", nargs="*")
    a = ap.parse_args()
    t = time.time()
    with mp.get_context("spawn").Pool(a.j) as pool:
        names = sorted(a.parts or PART_NAMES, key=lambda k: k not in SLOW)          # the slow ones first
        r = dict(pool.imap_unordered(one, names, chunksize=1))
    print(f"{len(r)} parts {time.time() - t:.0f} s; slowest:", sorted(((round(v), k) for k, v in r.items()), reverse=True)[:5])


if __name__ == "__main__":
    main()
