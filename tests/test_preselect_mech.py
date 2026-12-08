"""Preselect / commit mechanism: design margins and the writer-driven sequence (no CAD)."""
import math

from orf.params import load_config
from orf.preselect_mech import DEMO, Mech, Timeline


def test_design_margins():
    M = Mech(load_config())
    d = M.design_checks()
    assert d["ok"], d
    assert d["theta_pre_plus_tol_deg"] < d["ramp_starts_deg"]          # held short: the pins stay fully in
    assert d["clearance_at_bottom_minus_tol_mm"] >= 0.15                 # pressed to the bottom: every fork is free


def test_commit_force_below_tip_spring():
    M = Mech(load_config())
    f = M.commit_force()
    assert f["F_max"] < 0.5 * f["tip_spring"]


def test_rod_follows_cam():
    M = Mech(load_config())
    assert abs(M.rod_lift(0.0)) < 1e-9
    top = M.cam.dwell + M.cam.rise + M.cam.top / 2
    assert abs(M.rod_lift(top) - M.cam.lift) < 0.02


def test_demo_sequence():
    M = Mech(load_config())
    T = Timeline(M)
    fr = T.run(DEMO)
    assert not T.errors
    assert T.n_commit == 2
    s = M.s_travel
    # a knock while the finger moves changes only the staged state; the forks wait for the ring
    first_commit = next(i for i, st in enumerate(fr) if st["free"])
    for st in fr[:first_commit]:
        assert st["fork"] == [0.0, -s, 0.0, 0.0]
    assert fr[first_commit - 1]["staged"] == [True, False, False, False]
    end = fr[-1]
    assert end["staged"] == [True, False, True, False]
    assert all(abs(x - (-s if on else 0.0)) < 1e-9 for x, on in zip(end["fork"], end["staged"]))
    # the forks only move while the lock pins are clear of them
    for a, b in zip(fr[:-1], fr[1:]):
        if any(abs(x - y) > 1e-12 for x, y in zip(a["fork"], b["fork"])):
            assert b["free"] and b["eng"] < 0
    # the ring turns only at a commit station
    for st in fr:
        if st["th"] > 0:
            assert st["facing"] is not None and st["facing"][0] == "c"
    assert math.isclose(max(st["th"] for st in fr), M.theta(M.d_max))
