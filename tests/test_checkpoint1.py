import math

import numpy as np
import pytest

from orf.drive import size_ring
from orf.geneva import Geneva
from orf.params import load_config
from orf.writer import Cam, LatchTrain, plan, all_states

CFG = load_config()


def test_geneva_dimensions_and_motion():
    G = Geneva.from_config(CFG["writer"]["geneva"])
    assert G.a == pytest.approx(14.142, abs=1e-3) and G.b == pytest.approx(14.142, abs=1e-3)
    # one driver turn indexes the star by 90 deg, and the star only moves in the 90 deg window
    assert float(G.star_angle(3 * math.pi) - G.star_angle(math.pi)) == pytest.approx(math.pi / 2)
    assert float(G.star_angle(math.radians(-46))) == pytest.approx(0.0)
    assert float(G.star_angle(math.radians(46))) == pytest.approx(math.pi / 2)
    d1, _ = G.ratios()
    assert d1 == pytest.approx(G.a / (G.C - G.a), rel=1e-3)
    # play with a 0.4 mm gap: about +-2 deg
    assert math.degrees(G.lock_play()) == pytest.approx(1.97, abs=0.1)


def test_ring_sizes_keep_centre_distance():
    s = size_ring([0.8, 1.0], 26.0, 33.0, 7.0)
    for r in s:
        assert r["cd"] == pytest.approx(26.0)
    assert s[0]["z_small"] >= 17 and not s[0]["undercut"]


def test_cam_lift_and_rest():
    cam = Cam.from_config(CFG["writer"]["cam"])
    th = np.linspace(0, 2 * math.pi, 3601)
    assert cam.y(0.0 * th[:1])[0] == 0.0
    assert np.max(cam.y(th)) == pytest.approx(cam.lift)


def test_plan_uses_fewest_forward_turns():
    for turret in range(4):
        for s in all_states():
            for t in all_states():
                steps, _ = plan(turret, s, t)
                todo = [(i - turret) % 4 for i in range(4) if s[i] != t[i]]
                fwd = sum(k for kind, k in steps if kind == "F")
                assert fwd == (max(todo) if todo else 0)
                assert sum(1 for kind, _ in steps if kind == "K") == len(todo)


def test_latch_returns_to_off_against_blocked_sleeve():
    assert LatchTrain.from_config(CFG["module"]).return_margin() > 0


def test_spec_dimensions_fail_where_reported():
    from analysis.checkpoint1 import main
    est = main(CFG)
    ng = " ".join(est["fit"]["ng"])
    assert "仕様どおり" in ng and "基礎円4.0" in ng
    assert est["writer"]["proposed_switch_rate"] == 1.0
    assert est["writer"]["spec_design_switch_rate"] < 1.0
