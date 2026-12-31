"""Copy the 3D-printed parts (STEP for editing, STL for printing) from cad/out/ to print/, and
write print/README.md (part, count, size, note) from the manifests. Only print/README.md is kept
in git; the STEP and STL files go to GitHub Releases.

    python -m cad.export_print             # after cad.build_v2 and cad.build_finger
    python -m cad.export_print --release   # also the files for a release (needs CadQuery, about 2 min):
                                           #   dist/print_parts.zip     print/ (README, v2/, finger/)
                                           #   dist/assembly_v2.step.zip  every part (bought ones too) where it
                                           #   is at the first frame of viz/web/v2.html

Design 2 (案2): every part of cad.build_v2 except the bought ones and the steel leaf springs.
Finger: the printed bodies of cad.build_finger (the pins are steel).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import shutil
import struct
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cad" / "out"
DST = ROOT / "print"
DIST = ROOT / "dist"

# same lists as cad/build_v2.py (kept here so this script does not need CadQuery)
V2_ALL = ("plate", "ring", "lock_pin", "case", "input", "ring_gear", "output", "sleeve", "shifter", "fork", "slider",
          "button", "bracket", "cup", "cam", "rod", "c_spring", "ring_leaf", "rod_spring", "pulley",
          "transfer_center", "transfer_lay", "layshaft", "power_motor", "gearhead", "writer_motor",
          "writer_plate", "screw", "coupling", "writer_shaft", "g1", "g2", "g2_pin", "oneway",
          "input_collar", "lay_collar", "pinion_collar",
          "housing_mid", "housing_writer", "housing_motor", "gear_plate", "bolt_m2x6", "bolt_m2x12", "bolt_m2x25", "nut_m2", "screw_m3")
V2_NOT_PRINTED = ("c_spring", "ring_leaf",                                       # spring steel
                  "pulley", "power_motor", "gearhead", "writer_motor", "layshaft", "rod_spring", "screw",
                  "coupling", "writer_shaft", "g2_pin", "oneway",
                  "bolt_m2x6", "bolt_m2x12", "bolt_m2x25", "nut_m2", "screw_m3")                # bought
V2_PRINTED = tuple(k for k in V2_ALL if k not in V2_NOT_PRINTED)

# the direction each part is printed in (up, in the part's own axes)
BUILD_DIR = {k: "+z" for k in V2_PRINTED} | dict(ring="-z", plate="-z", bracket="-z", rod="-y", transfer_lay="-z",
                                                 palm="+x", wrist_plate="+x", yoke="-x", prox="-x", mid="+x", dist="+x")

FINGER_PRINTED = {
    "palm": "手のひら：ABD の軸（上下）を持つ",
    "wrist_plate": "手首の板：腱の入口",
    "yoke": "ヨーク：ABD で振れ、MCP のピンを持つ",
    "prox": "基節：MCP のプーリー、PIP のピンを持つ",
    "mid": "中節：PIP のプーリー、DIP のピンを持つ",
    "dist": "末節：DIP のプーリー",
}


def _copy(group: str, names) -> None:
    d = DST / group
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for n in names:
        for ext in ("step", "stl"):
            src = OUT / group / f"{n}.{ext}"
            if not src.exists():
                raise SystemExit(f"missing {src}: run python -m cad.build_{group} first")
            shutil.copy2(src, d / src.name)


def _cell(s: str) -> str:
    return s.replace("|", "｜").replace("\n", " ")


def _f32(b64: str) -> list[float]:
    raw = base64.b64decode(b64)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


def assembly(frame: int = 0) -> Path:
    """Every instance of viz/web/v2.html at `frame` (mechanism, bought parts, finger) as one STEP.
    Same placement as the page: a mechanism part at (x, y, z, rz) is translate . rotate_z . local;
    the finger's frame (x along the finger) is put on the forearm as (x, y, z) -> (y, z, x + dz),
    each finger body at its MuJoCo pose. Leaf springs are drawn unbent."""
    import cadquery as cq
    from OCP.gp import gp_Trsf, gp_Quaternion, gp_Vec

    man = json.loads((ROOT / "viz/web/v2/manifest.json").read_text())
    A = json.loads((ROOT / "viz/web/v2/anim.json").read_text())
    pose = _f32(A["pose"])
    nm = len(A["movers"])
    cache: dict[str, cq.Workplane] = {}

    def shape(group: str, part: str):
        k = f"{group}/{part}"
        if k not in cache:
            cache[k] = cq.importers.importStep(str(OUT / group / f"{part}.step"))
        return cache[k]

    def color(rgba):
        r, g, b, _ = rgba
        return cq.Color(r, g, b, 1.0)

    asm = cq.Assembly(name="tink_v2")
    mech = cq.Assembly(name="mechanism")
    for ins in man["instances"]:
        n = ins["name"]
        if ins["group"] == "fixed":
            x, y, z, rz = A["fixed"][n]
        else:
            o = (frame * nm + A["movers"].index(n)) * 4
            x, y, z, rz = pose[o:o + 4]
        mech.add(shape("v2", ins["part"]), name=n, color=color(ins["rgba"]),
                 loc=cq.Location(cq.Vector(x, y, z), cq.Vector(0, 0, 1), rz))
    asm.add(mech)

    F = A["finger"]
    root = gp_Trsf()        # finger frame -> world: columns (0,0,1), (1,0,0), (0,1,0), then + (0, 0, dz)
    root.SetValues(0, 1, 0, 0,
                   0, 0, 1, 0,
                   1, 0, 0, F["dz"])
    fp = _f32(F["pose"])
    nb = len(F["bodies"])
    body = {"world": gp_Trsf()}
    for i, b in enumerate(F["bodies"]):
        o = (frame * nb + i) * 7
        t = gp_Trsf()
        w, qx, qy, qz = fp[o + 3:o + 7]
        t.SetRotation(gp_Quaternion(qx, qy, qz, w))
        t.SetTranslationPart(gp_Vec(*fp[o:o + 3]))
        body[b] = t
    fin = cq.Assembly(name="finger")
    for p in F["parts"]:
        t = root.Multiplied(body[p["body"]])
        fin.add(shape("finger", p["name"]), name="finger_" + p["name"], color=color(p["rgba"]), loc=cq.Location(t))
    asm.add(fin)

    DIST.mkdir(exist_ok=True)
    step = DIST / "assembly_v2.step"
    asm.export(str(step))
    z = DIST / "assembly_v2.step.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
        f.write(step, step.name)
    print(f"assembly: {step.stat().st_size / 1e6:.0f} MB -> {z.name} {z.stat().st_size / 1e6:.0f} MB")
    step.unlink()
    return z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", action="store_true")
    a = ap.parse_args()
    _copy("v2", V2_PRINTED)
    _copy("finger", FINGER_PRINTED)

    man = {p["name"]: p for p in json.loads((ROOT / "viz/web/v2/manifest.json").read_text())["parts"]}
    rows_v2 = []
    for n in V2_PRINTED:
        p = man[n]
        size = " × ".join(f"{x:.1f}" for x in p["size_mm"])
        rows_v2.append(f"| `{n}` | {p['count']} | {size} | {_cell(p['note'])} |")
    rows_f = [f"| `{n}` | 1 | {_cell(note)} |" for n, note in FINGER_PRINTED.items()]

    text = f"""# 3D プリントする部品

3D プリントする部品の一覧です。`python -m cad.export_print` が作ります。

**STEP と STL のファイルは git に入れていません。** GitHub の Releases から、次の2つをダウンロードしてください。

- `print_parts.zip`：この一覧と、部品ごとの STEP・STL（`v2/`、`finger/`）
- `assembly_v2.step.zip`：組み立てた位置の STEP です。購入品と指を含む全部の部品が入っていて、展開すると約 160 MB あります。位置は `viz/web/v2.html` の最初のコマ（全部のクラッチが OFF、指はまっすぐ）です。板ばねは曲げる前の形です。

コードから作るときは、`cad.build_v2` と `cad.build_finger` のあとに `python -m cad.export_print --release` を実行します。`dist/` に2つの zip ができます（約2分）。

ファイルについて：

- `*.step`：形を直すためのファイルです。単位は mm です。CadQuery で作った形そのもので、作図の履歴はありません。Fusion、SolidWorks、FreeCAD などで、面を動かして直します。
- `*.stl`：そのまま印刷するためのファイルです（許容差 0.02 mm）。
- 部品ごとのファイルは、それぞれ自分の座標で置いてあり、組み立てた位置にはありません。組み立てた様子は `assembly_v2.step.zip` か、`viz/web/v2.html` で見られます。
- 元になる数値は `config/v2.yaml` と `config/finger.yaml` です。STEP を直したときは、どこをどう直したかを知らせてください。数値に戻すと、重なりと肉厚の確認（`cad.build_v2`、`cad.thickness --v2`）をやり直せます。

## 案2の機構とモジュール（`v2/`）

鋼の板ばね（`c_spring`、`ring_leaf`）と購入品は入っていません。購入品の一覧は `config/v2_bought.yaml` にあります。

| 部品 | 個数 | 大きさ [mm] | 説明 |
|---|---|---|---|
{chr(10).join(rows_v2)}

## 指（`finger/`）

関節のピン（鋼 φ3.4、MCP と PIP は腱の切り欠きつき）と ABD の軸（鋼 φ3）は入っていません。

| 部品 | 個数 | 説明 |
|---|---|---|
{chr(10).join(rows_f)}
"""
    (DST / "README.md").write_text(text)
    n = len(V2_PRINTED) + len(FINGER_PRINTED)
    size = sum(f.stat().st_size for f in DST.rglob("*") if f.is_file()) / 1e6
    print(f"{n} parts -> {DST}  ({size:.0f} MB)")
    if a.release:
        DIST.mkdir(exist_ok=True)
        z = DIST / "print_parts.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
            for p in sorted(DST.rglob("*")):
                if p.is_file():
                    f.write(p, Path("print") / p.relative_to(DST))
        print(f"parts: {z.name} {z.stat().st_size / 1e6:.0f} MB")
        assembly()


if __name__ == "__main__":
    main()
