"""Stage-A MuJoCo model: writing, driving, stopping, holding."""
import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from orf.sim import RevolverSim  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    return RevolverSim()


def test_pretension_is_kept(sim):
    sim.run_for(0.2)
    m, d = sim.m, sim.d
    T = (d.ten_length - m.tendon_lengthspring[:, 1]) * sim.meta["k_tendon"]
    assert np.all(np.abs(T - sim.cfg["sim"]["tendon"]["pretension"]) < 0.6)


def test_write_on_off(sim):
    sim.write({"MCP"})
    assert sim.latch == [False, True, False, False]
    assert sim.mode[1] in ("in", "free")
    sim.write(set())
    assert sim.latch == [False] * 4
    assert sim.mode == ["case"] * 4


def test_only_on_joint_moves_and_stops_on_goal(sim):
    sim.write({"PIP"})
    q0 = np.degrees(sim.q())
    sim.run_until(+1, {"PIP": 75})
    sim.run_for(0.3)                                       # let the coast settle
    q = np.degrees(sim.q())
    half_step = 0.5 * math.degrees(sim.pitch / sim.out_per_joint)   # inside the case dogs' capture window
    assert abs(math.degrees(sim.out(2) / sim.out_per_joint) - 75) < half_step
    others = np.delete(q - q0, 2)
    assert np.all(np.abs(others) < 1.0)
    sim.write(set())                                       # OFF: the case dogs take the output
    assert abs(math.degrees(sim.out(2) / sim.out_per_joint) - sim.goal_deg(2, 75)) < 0.2


def test_move_to_reaches_case_grid(sim):
    tg = {"ABD": 0, "MCP": 37.5, "PIP": 18.75, "DIP": 18.75}
    sim.move_to(tg)
    for k, v in tg.items():
        j = sim.J(k)
        assert abs(math.degrees(sim.q(j)) - v) < 2.0
    assert sim.latch == [False] * 4


def test_hold_with_load_all_off(sim):
    dq = sim.hold_with_load(sim.cfg["sim"]["fingertip_load"])
    assert sim.latch == [False] * 4                        # the motor plays no part (all OFF)
    assert np.all(np.abs(dq) < 8.0)                        # tendon stretch only


def test_pipelined_move_reaches_grid():
    from orf.params import load_config
    c = load_config()
    c["sim"]["writer"]["ratio"] = 100
    c["sim"]["writer"]["pipeline"].update(index_ahead=True, press_hold=True)
    s = RevolverSim(c)
    tg = {"MCP": 75, "PIP": 75, "DIP": 56.25}
    s.move_to(tg)
    for k, v in tg.items():
        assert abs(math.degrees(s.q(s.J(k))) - v) < 2.0
    assert s.latch == [False] * 4 and s.armed is None


def test_preselect_stage_then_commit():
    """Preselect: a knock only stages; the commit ring switches every fork at once."""
    import copy
    from orf.params import load_config
    c = copy.deepcopy(load_config())
    c["sim"]["writer"]["mechanism"] = "preselect"
    s = RevolverSim(c)
    assert s.S == 8 and s.spm == 2 and s.g12 == 3
    s.queue_stage({1, 2})
    s.wait_writer()
    assert s.staged == [False, True, True, False] and s.latch == [False] * 4   # forks untouched
    assert s.mode == ["case"] * 4
    n0 = s.n_commit
    s.queue_commit(s.station())
    s.wait_writer()
    assert s.n_commit == n0 + 1 and s.latch == [False, True, True, False]
    tg = {"MCP": 37.5, "PIP": 18.75}
    s.move_to(tg)
    for k, v in tg.items():
        assert abs(math.degrees(s.q(s.J(k))) - v) < 2.0
    assert s.latch == [False] * 4 and not s.c_armed
