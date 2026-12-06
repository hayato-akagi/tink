import math

import numpy as np
import pytest

from fmf import finger as fg
from fmf import linear
from fmf.eventsim import Drive, EventSim
from fmf.params import Derived, load_config, screw_torques


@pytest.fixture(scope="module")
def d():
    return Derived(load_config())


def test_spring_stiffness_from_frequency(d):
    assert np.allclose(d.K, d.J_r * (2 * np.pi * d.f) ** 2)
    # two push springs at radius r: k_t = 2 k r^2
    k_lin = d.K / (2 * d.spring_radius**2)
    assert k_lin[0] == pytest.approx(591, rel=0.01)  # N/m


def test_screw_self_locking():
    _, lo8 = screw_torques(10, 0.008, 0.007, math.radians(15), 0.15)
    _, lo2 = screw_torques(10, 0.002, 0.007, math.radians(15), 0.15)
    assert lo8 < 0 < lo2          # 8 mm lead back-drives, 2 mm self-locks
    T, _ = screw_torques(10, 0.0, 0.007, math.radians(15), 0.0)
    assert T == pytest.approx(0.0)


def test_joint_per_tooth(d):
    assert math.degrees(d.joint_per_tooth) == pytest.approx(1.9099, rel=1e-3)


def test_tendon_kinematics_roundtrip(d):
    q = np.radians([20.0, 35.0, 50.0])
    assert np.allclose(fg.joints_from_collars(d, fg.collars_from_joints(d, q)), q)


def test_tendon_tension_tip_force(d):
    # extended finger, 2 N tip force, no gravity -> DIP tendon 2*0.02/0.008 = 5 N
    T = fg.tendon_tensions(d, np.zeros(3), 2.0) - fg.tendon_tensions(d, np.zeros(3), 0.0)
    assert T[2] == pytest.approx(5.0, rel=1e-6)
    assert T[0] == pytest.approx(2 * 0.045 / 0.008, rel=1e-6)


def test_time_domain_matches_linear_without_escapement(d):
    a, _, _ = linear.required_amplitudes(d)
    for k in (0, 5):
        r = EventSim(d, a, [Drive(k, 0.0)], escapement=False, clip=False).run(2.0)
        amp = np.abs(r.phi[r.t > 1.5, k]).max()
        assert amp == pytest.approx(d.amp_target, rel=0.01)


def test_timestep_halving(d):
    freqs, a = linear.drive_plan(d)
    res = []
    for dt in (None, 0.5):
        sim = EventSim(d, a, [Drive(2, 0.0)], freqs=freqs, q0=np.radians([45, 50, 40]))
        if dt:
            sim.dt *= dt
        r = sim.run(1.0)
        res.append((r.beats[2], np.abs(r.phi[r.t > 0.7, 2]).max()))
    assert abs(res[0][0] - res[1][0]) <= 1
    assert res[0][1] == pytest.approx(res[1][1], rel=0.01)
