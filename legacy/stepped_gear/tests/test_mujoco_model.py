import itertools

import mujoco
import numpy as np
import pytest

from fmf.sim import FingerSim


@pytest.fixture(scope="module")
def sim():
    return FingerSim()


def lengths(s, q_deg):
    for j, a in enumerate(s.jq):
        s.d.qpos[a] = np.radians(q_deg[j])
    mujoco.mj_forward(s.m, s.d)
    return s.d.ten_length.copy()


def test_moment_arms_and_constant_loops(sim):
    """Each joint's own strands have +-pulley_radius, no coupling, constant loop length."""
    r = np.array(sim.cfg["finger"]["pulley_radius"])
    L0 = lengths(sim, [0, 0, 0, 0])
    for q in itertools.product([-19, 0, 19], [1, 45, 89], [1, 50, 99], [1, 40, 79]):
        q = np.array(q, float)
        M = []
        for j in range(4):
            e = np.zeros(4); e[j] = 0.01
            M.append((lengths(sim, q + e) - lengths(sim, q - e)) / (2 * np.radians(0.01)))
        M = np.array(M).T
        ideal = np.zeros((8, 4))
        for j in range(4):
            ideal[2 * j, j], ideal[2 * j + 1, j] = -r[j], r[j]
        assert np.abs(M - ideal).max() < 1e-6
        L = lengths(sim, q)
        assert np.allclose(L[0::2] + L[1::2], L0[0::2] + L0[1::2], atol=1e-9)
    lengths(sim, [0, 0, 0, 0])


def test_stage_ratio_moves_joints_in_ratio():
    s = FingerSim()
    s.write({"MCP": "F1", "PIP": "F1", "DIP": "F2"})
    s.run_until(+1, "MCP", 60)
    q = np.degrees(s.q())
    assert q[1] == pytest.approx(60, abs=2)
    assert q[2] == pytest.approx(q[1], abs=1.5)
    assert q[3] == pytest.approx(q[1] / 2, abs=1.5)
    assert abs(q[0]) < 0.5            # ABD stays in the stop stage
