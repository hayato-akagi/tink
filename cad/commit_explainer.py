"""Explainer animation of one commit (viz/web/commit.html): the same parts and the same motion
as the parts page (orf/preselect_mech.py), slowed down and cut into chapters, each with its
camera, the parts that matter (the rest is faded), labels and the chain of parts that push.

Usage: python -m cad.commit_explainer   (after python -m cad.build_preselect, which writes the meshes)
Writes viz/web/parts/commit_anim.json.
"""
from __future__ import annotations

import base64
import json
import pathlib

import numpy as np

from orf.params import load_config
from orf.preselect_mech import Mech, Timeline, instance_list, poses, springs, tendon_spec

WEB = pathlib.Path(__file__).resolve().parents[1] / "viz" / "web" / "parts"

# the chain of parts that push each other (ids used by the chapters)
CHAIN = [
    ("cam", "カム（書き込みモーターの逆転）"),
    ("rod", "押し棒"),
    ("button", "ボタン（ハートカムが ON/OFF を覚える）"),
    ("slider", "予約スライダ（ピンがボタンの溝カムに入る）"),
    ("pspring", "予約ばね（縮んで待つ）"),
    ("plunger", "反映プランジャ"),
    ("ppin", "プランジャのピン → リングの窓の縁"),
    ("ring", "反映リング（回る）"),
    ("groove", "リング上面の溝 → ロックピンの足"),
    ("lock", "ロックピン（フォークの溝から抜ける・戻る）"),
    ("fork", "フォーク（予約ばねに押されて動く）"),
    ("fspring", "フォークのばね → シフタ"),
    ("sleeve", "スリーブ（爪がかみ合う・外れる）"),
    ("rspring", "リングの戻しばね"),
    ("power", "リングギア → 入力歯車 → 入力の爪（いつも回る）"),
    ("outshaft", "スリーブ → 出力軸（スプライン）→ 太陽歯車"),
    ("planet", "遊星（固定の内歯車の上を転がる）→ キャリア"),
    ("drum", "ドラム（出力軸の 1/4）→ 腱 → ガイド滑車 → 指の関節"),
]

M0, M1 = "ABD", "MCP"          # module 0 (OFF -> ON) and module 1 (ON -> OFF) in this story

KEY_PARTS = {
    "ring": ["ring"], "plunger": ["plunger_1", "ppin_1"], "lock": [f"lockpin_{j}" for j in range(4)],
    "fork0": ["fork_0", "shifter_0", "sleeve_0", "slider_0", "spin_0"], "fork1": ["fork_1", "shifter_1", "sleeve_1", "slider_1", "spin_1"],
    "button0": ["button_0"], "button1": ["button_1"], "rod": ["rod_body", "rod_cap", "cam", "cup"],
    "input": ["input_0", "input_1"],
    "train0": ["ingear_0", "input_0", "sleeve_0", "oshaft_0", "planet_0_0", "planet_0_1", "planet_0_2", "drum_0", "pulleys_0", "pghouse_0"],
    "train1": ["ingear_1", "input_1", "sleeve_1", "oshaft_1", "planet_1_0", "planet_1_1", "planet_1_2", "drum_1", "pulleys_1", "pghouse_1"],
    "power": ["ringgear", "pinion"],
}


def focus(*keys):
    out = []
    for k in keys:
        out += KEY_PARTS.get(k, [k])
    return out


# cameras (mm, part frame: z = forearm axis toward the wrist; module 0 (ABD) at (26, 0), module 1 (MCP) at (0, 26);
# the commit station used here is the one between MCP and PIP, at 135 deg)
CAM = {
    "over": dict(pos=[62, -88, 78], target=[10, 8, 0]),
    "top": dict(pos=[2, -14, 95], target=[2, 8, 2]),
    "mod0": dict(pos=[30, -62, 18], target=[22, 0, 1]),
    "mod1": dict(pos=[62, 30, 18], target=[0, 22, 1]),
    "ring": dict(pos=[-26, -36, 56], target=[-3, 11, 4]),
    "lock": dict(pos=[24, -34, 22], target=[17, 2, 4.5]),
    "both": dict(pos=[60, -55, 45], target=[14, 14, 2]),
    "train": dict(pos=[100, 100, 40], target=[10, 10, 5]),
    "drum0": dict(pos=[44, -40, 44], target=[26, 0, 22]),
}


def build():
    c = load_config()
    M = Mech(c)
    T = Timeline(M, fps=30, t_station=1.4, t_rev=6.0, fork_speed=0.9, spin_rps=0.3)
    chapters = []

    def chap(ops, t_rev=6.0, **kw):
        a = len(T.frames)
        T.t_rev = t_rev                                  # one cam turn [s]: slower where the commit happens
        T.run(ops)
        chapters.append(dict(a=a, b=len(T.frames), **kw))

    # labels: [instance, text, offset from the instance's position (mm)]
    lab_ring = ["ring", "反映リング", [0, -17, 4]]
    lab_pl = ["plunger_1", "反映プランジャとピン", [-14, 14, -2]]
    lab_lp = ["lockpin_0", "ロックピン", [15.5, 0, 7.5]]
    lab_fk = ["fork_0", "フォーク", [-9, -2, 10]]
    lab_sl = ["slider_0", "予約スライダ", [-8, -3, 16]]
    lab_bt = ["button_0", "ボタン", [13.5, 0, -3]]
    lab_sv = ["sleeve_0", "スリーブ", [-4, -8, -6]]
    lab_in = ["input_0", "入力の爪", [-4, -8, -12]]
    lab_rod = ["rod_cap", "押し棒", [0, 0, -3]]
    lab_rg = ["ringgear", "リングギア（動力）", [0, -37.5, -25]]
    lab_ig = ["ingear_0", "入力歯車", [9, -4, -25]]
    lab_d0 = ["drum_0", f"{M0} のドラム", [0, -8.5, 24]]
    lab_d1 = ["drum_1", f"{M1} のドラム", [-8.5, 0, 24]]
    lab_os = ["oshaft_0", "出力軸と遊星", [0, -11, 16]]
    lab_bt1 = ["button_1", "ボタン", [0, 13.5, -3]]
    lab_sl1 = ["slider_1", "予約スライダ", [3, -8, 16]]
    lab_fk1 = ["fork_1", "フォーク", [2, -9, 10]]

    tour = [
        (["ring"], "反映リング：中心の周りに回る薄い輪。4か所の張り出しに窓がある"),
        (["plunger_1", "ppin_1"], "反映プランジャ：モジュールの間を径方向に動く棒。上に立つピンがリングの窓に入っている"),
        ([f"lockpin_{j}" for j in range(4)], "ロックピン ×4：足がリングの溝に、先がフォークの溝に入っている"),
        (["fork_0", "fork_1"], "フォーク：スリーブを動かす板。ロックピンが入っている間は動けない"),
        (["slider_0", "spin_0", "slider_1", "spin_1"], "予約スライダ：ボタンといっしょに動き、予約ばねでフォークを押す"),
        (["shifter_0", "sleeve_0", "shifter_1", "sleeve_1"], "シフタとスリーブ：フォークがばね越しに押す。スリーブの爪が入力の爪かケースの爪にかみ合う"),
        (["button_0", "button_1"], "ボタン：押し棒がノックする。ON/OFF の位置はハートカムが覚える"),
        (["rod_body", "rod_cap", "cam", "cup"], "押し棒とカム：書き込みモーターの逆転でカムが押し棒を押す。正転でターレットごと向きを変える"),
        (["ringgear", "pinion", "ingear_0", "ingear_1", "ingear_2", "ingear_3"], "リングギアと入力歯車：動力モーターのピニオンがリングギアを回し、4つの入力歯車と入力の爪をいつも同時に回す"),
        (["oshaft_0", "planet_0_0", "planet_0_1", "planet_0_2", "drum_0", "pulleys_0", "oshaft_1", "planet_1_0", "planet_1_1", "planet_1_2", "drum_1", "pulleys_1"],
         "クラッチの先：出力軸 → 遊星（1/4 に減速）→ ドラム → 腱。スリーブが入力の爪にかみ合ったときだけ回る"),
    ]
    chap([("wait", 1.6 * len(tour) + 0.6)], title="0. 関係する部品",
         body=f"この例では、{M1} が ON で動いています。次の動作で {M0} を ON に、{M1} を OFF にします。関係する部品を順に光らせます。",
         why="反映は「予約」と「一斉切り替え」の2段に分かれています。ボタンを押しただけではクラッチは動きません。",
         cam="over", cut=False, focus=[], chain=[], tour=tour, labels=[lab_ring, lab_pl, lab_lp, lab_rod])
    chap([("K",), ("wait", 1.4)], title=f"1. 予約：{M0} のボタンをノック",
         body="押し棒がボタンを押すと、ボタンの溝カムに入ったピンが予約スライダを 2.2 mm 下げます。下の予約ばねが縮みます。",
         why="フォークはロックピンが溝で止めているので動きません。動いている関節のクラッチは、ここでは何も変わりません。",
         cam="mod0", cut=True, focus=focus("button0", "rod", "fork0", "lockpin_0"), chain=["cam", "rod", "button", "slider", "pspring"],
         labels=[lab_bt, lab_sl, lab_fk, lab_lp, lab_rod])
    chap([("wait", 0.4), ("F", 2), ("wait", 0.4), ("K",), ("wait", 1.2)], title=f"1b. 予約：{M1} のボタンをノック（OFF の予約）",
         body=f"正転でターレットを {M1} へ送り、ノックします。ハートカムが OFF の位置になり、予約スライダが 2.2 mm 上がって、上の予約ばねが縮みます。",
         why=f"{M1} はまだ動いています。フォークはロックピンが止めているので、{M1} のクラッチはかみ合ったままです。",
         cam="mod1", cut=False, focus=focus("button1", "rod", "fork1", "lockpin_1"), chain=["cam", "rod", "button", "slider", "pspring"],
         labels=[lab_bt1, lab_sl1, lab_fk1, lab_rod])
    chap([("wait", 0.4), ("F", 1), ("wait", 0.6)], title="2. ターレットを反映の位置へ",
         body=f"書き込みモーターの正転で、押し棒が 45° 回り、{M1} と PIP の間の反映プランジャを向きます。",
         why="反映プランジャはモジュールの間にあり、どの間で押しても同じリングが回ります。",
         cam="top", cut=False, focus=focus("rod", "plunger", "ring"), chain=["rod"], labels=[lab_rod, lab_pl, lab_ring])
    chap([("CP",), ("wait", 1.6)], t_rev=12.0, title="3. 手前まで押して待つ",
         body="押し棒がプランジャを 1.1 mm 押します。ピンが窓の縁を押し、リングが 5.5° 回ります。",
         why="溝は 7.2° までは同じ半径（平ら）なので、ロックピンはまだ下がりません。押し棒の誤差 +0.3 mm があっても大丈夫です。",
         cam="ring", cut=False, focus=focus("rod", "plunger", "ring", "lock"), chain=["cam", "rod", "plunger", "ppin", "ring"],
         labels=[lab_pl, lab_ring, lab_lp])
    chap([("power", False), ("wait", 2.2)], title="4. 指の動作が終わり、動力が止まる",
         body=f"{M1} の入力の爪が止まります。ここまで {M1} は動き続けていました。",
         why="反映は、指が止まっている（爪に力がかかっていない）ときだけ行います。",
         cam="both", cut=False, focus=focus("input", "fork0", "fork1"), chain=[], labels=[lab_in])
    a_commit = len(T.frames)
    T.t_rev = 36.0
    T.run([("CL",)])
    T.run([("wait", 1.2)])
    b_commit = len(T.frames)
    fr = T.frames
    th = np.array([f["th"] for f in fr])
    lo, hi = M.drop_deg
    i_lo = next(i for i in range(a_commit, b_commit) if th[i] >= lo)
    i_hi = next(i for i in range(i_lo, b_commit) if th[i] >= hi - 1e-9)
    tgt = [-M.s_travel if s else 0.0 for s in fr[b_commit - 1]["staged"]]
    i_fk = next(i for i in range(i_hi, b_commit) if all(abs(x - y) < 1e-9 for x, y in zip(fr[i]["fork"], tgt))) + 1
    i_back = next(i for i in range(i_fk, b_commit) if th[i] < hi - 1e-9)
    i_lock = next(i for i in range(i_back, b_commit) if th[i] <= lo + 1e-9)
    commit = [
        (a_commit, i_lo, "5a. 反映：残りを押す", "押し棒がプランジャをさらに押し、リングが 7.2° まで回ります。",
         "リングを回せるのは、プランジャのピンだけです（窓の縁の形で、1 mm 押すと 5° 回る）。", "ring",
         focus("rod", "plunger", "ring", "lock"), ["rod", "plunger", "ppin", "ring"], [lab_pl, lab_ring, lab_lp]),
        (i_lo, i_hi, "5b. 溝がロックピン4本を一度に下げる（7.2〜11°）",
         "リング上面の溝が内側へ曲がっていて、足を引くので、ロックピンが 1 mm 内へ動きます。先がフォークの溝から抜けます。",
         "4本とも同じリングの溝で動くので、全部のフォークが同時に放されます。", "lock",
         focus("ring", "lock", "fork0"), ["ring", "groove", "lock"], [lab_lp, lab_fk]),
        (i_hi, i_fk, "5c. 放されたフォークを予約ばねが押す",
         f"{M0}：縮んでいた予約ばねがフォークを押し下げ、フォークがシフタを押し、スリーブが入力の爪にかみ合います（ON）。{M1} は反対へ動き、ケースの爪にかみ合います（OFF）。",
         "予約していない側（ばねが釣り合っている）のフォークは動きません。爪の山が当たったら、フォークのばねが縮んで待ちます。", "mod0",
         focus("fork0", "fork1", "lock", "input"), ["pspring", "fork", "fspring", "sleeve"], [lab_fk, lab_sl, lab_sv, lab_in, lab_fk1]),
        (i_fk, i_back, "5d. 押し棒が戻る", "カムが下がり、押し棒とプランジャが戻ります。リングは戻しばねで戻り始めます。",
         "フォークはもう新しい側にいます。", "ring", focus("rod", "plunger", "ring", "lock"), ["rspring", "ring"], [lab_ring, lab_pl]),
        (i_back, i_lock, "5e. 溝がロックピンを外へ押し戻す（11〜7.2°）",
         "リングが戻ると、溝がロックピンの足を外へ押し、先がフォークのもう一方の溝に入ります。",
         "溝はロックピンを内にも外にも押すので、ばねなしで確実に入ります。これでフォークは新しい位置で固定されます。", "lock",
         focus("ring", "lock", "fork0"), ["rspring", "ring", "groove", "lock"], [lab_lp, lab_fk]),
        (i_lock, b_commit, "5f. ロックし直した", "リングが 0° に戻り、プランジャも元の位置です。",
         "予約ばねは釣り合った状態に戻っています。", "ring", focus("ring", "lock", "plunger"), [], [lab_ring, lab_lp]),
    ]
    rate = {"5d": 3.0, "5f": 4.0}                     # playback speed: the cam's slow return is not the point
    for a, b, title, body, why, cam, fo, ch, lb in commit:
        chapters.append(dict(a=a, b=b, title=title, body=body, why=why, cam=cam, cut=cam in ("mod0", "lock"), focus=fo, chain=ch,
                             labels=lb, rate=rate.get(title[:2], 1.0)))
    chap([("power", True), ("wait", 4.0)], title=f"6. 動力が戻る：{M0} のドラムが回り、{M1} のドラムは止まる",
         body=f"リングギアが4つの入力歯車をいつも同時に回します。{M0} はスリーブが入力の爪にかみ合ったので、出力軸・遊星・ドラムが回り、腱（白い印）が動きます。{M1} はスリーブがケースの爪にかみ合ったので、出力軸が止められ、ドラムも腱も動きません。",
         why="ロックピンがフォークを止める位置（溝）が、スリーブがどちらの爪にかみ合うかを決め、それがドラムを回すか止めるかを決めます。",
         cam="train", cut=False, focus=focus("power", "train0", "train1"), chain=["power", "outshaft", "planet", "drum"],
         labels=[lab_rg, lab_ig, lab_d0, lab_d1])
    chap([("wait", 5.0)], title=f"7. {M0} のクラッチの先（断面）",
         body="スリーブは出力軸のキーに沿って動き、回るときは出力軸と一緒です。出力軸の先の太陽歯車が遊星3つを回し、遊星は固定の内歯車の上を転がるので、キャリア（ドラムと一体）は出力軸の 1/4 で回ります。ドラムの腱はガイド滑車で手首へ向きを変えます。",
         why="N2 = 4 の減速で、関節のずれとガタが 1/4 になります（REPORT 1.5）。",
         cam="drum0", cut=True, focus=focus("train0"), chain=["outshaft", "planet", "drum"], labels=[lab_d0, lab_os])
    assert not T.errors, T.errors
    return M, T, chapters


def main():
    M, T, chapters = build()
    fr = T.frames
    inst = instance_list(M)
    FP = [poses(M, st) for st in fr]
    movers = [n for n, *_r, g in inst if g == "move"]
    arr = np.array([[FP[f][n] for n in movers] for f in range(len(fr))], "<f4")
    spr = np.array([springs(M, st) for st in fr], "<f4")
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a, "<f4").tobytes()).decode()
    state = [dict(th=round(st["th"], 3), drop=round(M.drop(st["th"]), 3), eng=round(st["eng"], 3), free=st["free"],
                  d=round(max(st["d"]), 3), b=[round(x, 3) for x in st["b"]], fork=[round(x, 3) for x in st["fork"]],
                  staged=st["staged"], active=st["active"], power=st["power"]) for st in fr]
    lo, hi = M.drop_deg
    out = dict(tendons=tendon_spec(M), fps=T.fps, n=len(fr), movers=movers, pose=b64(arr), springs=b64(spr), n_springs=int(spr.shape[1]),
               fixed={n: [round(float(v), 4) for v in FP[0][n]] for n, *_r, g in inst if g == "fixed"},
               instances=[dict(name=n, part=p, rgba=[*map(float, c), float(a)], group=g) for n, p, _, c, a, g in inst],
               chapters=chapters, cams=CAM, chain=CHAIN, state=state, st_ang=M.st_angs[1],
               geom=dict(drop_deg=[lo, hi], drop=M.drop_max, g=M.g, th_pre=round(M.theta(M.p_need - M.ps["pre_press_margin"] - M.p_rest), 2),
                         th_max=round(M.theta(M.d_max), 2), ring_r=M.rg["lobe"]["r_outer"]))
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "commit_anim.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(len(fr), "frames", round(len(fr) / T.fps, 1), "s", [(c["title"], c["a"], c["b"]) for c in chapters])


if __name__ == "__main__":
    main()
