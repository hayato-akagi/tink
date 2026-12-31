"""Design 2 (config/v2.yaml, orf/v2_mech.py): the design numbers, the leaf springs and the demo's order."""
import math

from orf.leaf import CSpring
from orf.v2_mech import V2, Timeline


def test_design_numbers():
    V = V2()
    d = V.design_checks()
    assert d["ok"], d
    assert abs((V.z_r - V.z_s) * V.m / 2 - V.Rm) < 1e-9            # gears mesh at the module radius
    assert math.pi * V.m / 2 >= V.c["rules"]["printed_min"]          # tooth thickness at the pitch circle


def test_c_spring_beam_matches_roark():
    """Open ring loaded out of plane at its tip (Roark): bending + torsion."""
    R, w, t, ph = 6.5, 2.0, 0.3, 270
    c = CSpring(R, w, t, ph)
    th, E, G = math.radians(ph), 193e3, 74e3
    EI, GJ = E * w * t ** 3 / 12, G * w * t ** 3 / 3 * (1 - 0.63 * t / w)
    d = R ** 3 * ((th / 2 - math.sin(2 * th) / 4) / EI + (1.5 * th - 2 * math.sin(th) + math.sin(2 * th) / 4) / GJ)
    assert abs(c.k * d - 1) < 0.01


def test_leaf_springs_in_range():
    d = V2().design_checks()
    cs, rl = d["c_spring"], d["return_leaf"]
    assert cs["F_end"] > 0.2 and cs["F_start"] < 2.0 and cs["stress_max"] < 550
    assert rl["stress_max"] < 550 and rl["torque"][0] > 1.5


def test_demo_switches_as_staged():
    V = V2()
    fr = Timeline(V).run()
    assert fr[0]["active"] == [False] * 4
    first = next(f for f in fr if any(f["active"]))
    assert first["active"] == [False, True, True, False]
    assert fr[-1]["active"] == [False, True, True, True]
    for f in fr:                                                    # forks move only while the pins are clear
        if any(0 < abs(x) < V.s_travel for x in f["fork"]):
            assert f["eng"] < 0
        for x in f["c_defl"]:                                       # the C leaf never bends past its design value
            assert abs(x) <= V.s_travel + V.cs_cfg["preload"] + 1e-9
    # outputs turn only when on, by whole dog pitches; the finger ends with PIP at 45 deg
    assert abs(fr[-1]["inp"] / V.dog_pitch - round(fr[-1]["inp"] / V.dog_pitch)) < 1e-9
    assert [round(q, 6) for q in fr[-1]["q"]] == [0.0, 0.0, 45.0, 0.0]
    for f in fr:
        for q, (lo, hi) in zip(f["q"], V.c.get("joint_range", [[-20, 20], [0, 90], [0, 100], [0, 80]])):
            assert lo - 1e-9 <= q <= hi + 1e-9


def test_cup_post_wall_and_clearance():
    """The return spring's tab stands on the cup rim's whole width; its 45-degree wall stays 1.5 thick between the
    cam's corner and the ring's cone, and clear of both."""
    V = V2()
    cp, cup, wb = V.rs["cup_post"], V.c["writer"]["cup"], V.cm["web"]
    ri, ro = cup["r"]
    assert ro - ri >= 1.5
    r2 = math.sqrt(2)
    outer = ro + cp["z_v"]                                                # the wall's outer face: r + z
    zu = V.c["writer"]["cam"]["z"][1] + cp["cam_gap"]
    rs, z0 = V.rs, V.rod["fork"]["tab_z"][0]
    inner = -V.rs_geom()["hole_post"] + rs["hole_d"] / 2 + 0.2 + z0        # the 45-degree rib under the lip: r + z
    assert (outer - inner) / r2 >= 1.5 and inner - zu < ri                 # the wall between them; the rib starts on the rim
    assert (cup["r"][1] + wb["cup_gap"] + wb["z_cone"] - outer) / r2 >= 0.19
    assert ri - (V.r_base + V.cam.lift) >= 0.5


def test_ring_goes_in_past_the_hooks():
    """The ring's rim notches: over the plate's hooks when it is turned by insert_deg, never while it works (0 .. theta max)."""
    V = V2()
    hk = V.cm["hooks"]
    lip = math.degrees(hk["width"] / 2 / hk["r"][0])
    assert hk["notch_half_deg"] >= lip + 0.5 and hk["notch_r"] < hk["lip_r"]
    notch = -hk["insert_deg"] + V.theta(V.d_max())                        # its centre, from the hook, at the most turned
    assert notch + hk["notch_half_deg"] + hk["wider_deg"] < -lip - 5


def test_sliding_gaps():
    """Printed faces that slide on each other stand about 0.3 apart; the play they add leaves the lock pins clear."""
    V = V2()
    c, cm, mo = V.c, V.cm, V.mo
    rg, pl, hk, lp = cm["ring"], c["plate"], cm["hooks"], c["lock_pin"]
    near = lambda a: 0.299 <= a <= 0.45
    assert near(rg["r"][0] - pl["spigot"]["r"][1]) and near(pl["z"][0] - rg["top"]["z"]) and near(rg["z"][0] - hk["lip_z"][1])
    assert near(V.Rm - mo["case"]["r"][1] - rg["r"][1])                                            # ring : case
    assert near(rg["z"][0] - lp["z"][1]) and near(lp["z"][0] - mo["nose"]["floor_z"][1]) and near(mo["nose"]["y_wall"][0] - lp["size"] / 2)
    assert near(mo["case"]["r"][0] - mo["fork_rail"]["r"][1]) and near(mo["fork_rail"]["r"][0] - mo["sleeve"]["r"])
    assert near(mo["sleeve"]["groove"]["half"] - mo["shifter"]["half"]) and near(mo["case"]["r"][0] - mo["slider"]["y"][1])
    # the ring's and the fork's radial play and the peg's in its groove, together, against the pins' spare drop
    play = [rg["r"][0] - pl["spigot"]["r"][1], (cm["groove"]["width"] - lp["peg"]["d"]) / 2]
    assert V.drop_max - mo["fork_notch"]["depth"] > sum(play) + 0.2


def test_sleeve_follows_the_fork():
    """The fork's window and the sleeve's groove leave the dogs well engaged: travel minus the play, past the gap between the dogs."""
    mo = V2().mo
    lost = (mo["fork_rail"]["window_half"] - mo["shifter"]["half"]) + (mo["sleeve"]["groove"]["half"] - mo["shifter"]["half"])
    gap = mo["s_travel"] - mo["dogs"]["height"]
    assert mo["s_travel"] - lost - gap >= 0.6 * mo["dogs"]["height"]


def test_collars_fill_the_shafts():
    c = V2().c
    ic, idc, f = c["collars"]["input"], c["module"]["input_disc"], c["gears"]["small_face"]
    assert 0.2 <= ic["flange"]["z"][0] - f[1] <= 0.4 and 0.15 <= c["module"]["case"]["z"][0] - ic["flange"]["z"][1] <= 0.4
    assert 0.2 <= idc["z"][0] - ic["plug"]["z_top"] <= 0.4
    la, wd = c["collars"]["lay"], c["writer_drive"]
    assert 0.2 <= la["z"][0] - c["power"]["transfer"]["z"][1] <= 0.4 and 0.15 <= wd["plate"]["z"][0] - la["z"][1] <= 0.4
    assert 0.2 <= wd["geneva"]["z"][0] - wd["g1"]["hub"]["z"][1] <= 0.4
