import math

import numpy as np
import pytest

from fmf import finger as fg
from fmf import linear
from fmf.eventsim import Drive, EventSim
from fmf.params import Derived, load_config, min_shaft_speed, screw_torques, slip_time


@pytest.fixture(scope="module")
def d():
    return Derived(load_config())


def test_springs_retuned_to_target_peaks(d):
    C_eq = linear.escapement_damping(d, d.E_unlock_noload)
    pk = linear.ring_peaks(d, C=C_eq, fine=True)
    assert np.allclose(pk, d.f_target, rtol=1e-3)


def test_spring_error_scales_K():
    base = Derived(load_config())
    err = [1.05, 0.95, 1, 1, 1, 1]
    dd = Derived(load_config(overrides={"resonator": {"spring_error": err}}))
    assert np.allclose(dd.K, base.K * np.array(err))
    assert np.allclose(dd.K_nominal, base.K)


def test_screw_self_locking():
    _, lo8 = screw_torques(10, 0.008, 0.007, math.radians(15), 0.15)
    _, lo2 = screw_torques(10, 0.002, 0.007, math.radians(15), 0.15)
    assert lo8 < 0 < lo2          # 8 mm lead back-drives, 2 mm self-locks


def test_joint_per_tooth(d):
    assert math.degrees(d.joint_per_tooth) == pytest.approx(1.9099, rel=1e-3)


def test_channel_map_inverse(d):
    for j in range(d.n_joints):
        assert d.ch_joint[d.joint_A[j]] == j and d.ch_dir[d.joint_A[j]] == 1
        assert d.ch_joint[d.joint_B[j]] == j and d.ch_dir[d.joint_B[j]] == -1


def test_tendon_kinematics_roundtrip(d):
    q = np.radians([20.0, 35.0, 50.0])
    assert np.allclose(fg.joints_from_collars(d, fg.collars_from_joints(d, q)), q)


def test_tendon_tension_tip_force(d):
    T = fg.tendon_tensions(d, np.zeros(3), 2.0) - fg.tendon_tensions(d, np.zeros(3), 0.0)
    r, rp = d.r_pulley, d.r_pass
    f3 = 2 * 0.020 / r
    f2 = (2 * 0.045 - rp * f3) / r
    f1 = (2 * 0.090 - rp * (f2 + f3)) / r
    assert np.allclose(T, [f1, f2, f3])


def test_min_shaft_speed_consistent():
    a, th, t = 8000.0, math.radians(12), 0.009
    om = min_shaft_speed(th, a, t)
    assert slip_time(th, a, om)[0] == pytest.approx(t, rel=1e-6)


def test_time_domain_matches_linear_without_escapement(d):
    a, _, _ = linear.required_amplitudes(d)
    for k in (0, 5):
        r = EventSim(d, a, [Drive(k, 0.0)], escapement=False, clip=False).run(2.0)
        amp = np.abs(r.phi[r.t > 1.5, k]).max()
        assert amp == pytest.approx(d.amp_target, rel=0.01)


def test_timestep_halving(d):
    freqs, a, kick, hold = linear.drive_plan(d)
    res = []
    for scale in (1.0, 0.5):
        sim = EventSim(d, a, [Drive(2, 0.0, amp=kick[2], hold=hold[2])], q0=np.radians([45, 50, 40]))
        sim.dt *= scale
        r = sim.run(1.0)
        res.append((r.beats[2], np.abs(r.phi[r.t > 0.7, 2]).max()))
    assert abs(res[0][0] - res[1][0]) <= 1
    assert res[0][1] == pytest.approx(res[1][1], rel=0.02)
