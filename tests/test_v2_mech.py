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
