import math

import numpy as np
import pytest

from fmf.finger import Finger, eyelet_length_change
from fmf.motor import DCMotor, rest_to_rest
from fmf.params import load_config, rpm, screw_efficiency
from fmf.transmission import make_outputs


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_motor_reproduces_datasheet_max_efficiency_point(cfg):
    m = cfg["parts"]["motor"]
    mot = DCMotor.from_config(m)
    i, V = mot.steady(m["maxeff_torque"], rpm(m["maxeff_rpm"]))
    assert i == pytest.approx(m["maxeff_current"], rel=0.02)
    assert V == pytest.approx(m["V_nominal"], rel=0.02)


def test_screw_efficiency_lead8(cfg):
    ls = cfg["parts"]["lead_screw"]
    eta = screw_efficiency(ls["lead"], ls["d_mean"], math.radians(ls["thread_half_angle_deg"]), ls["mu"])
    assert 0.6 < eta < 0.7


def test_finger_tensions_by_hand(cfg):
    f = Finger.from_config(cfg["finger"])
    T = f.tensions(np.zeros(4))
    # DIP: 2 N * 20 mm / 8 mm (+ tiny gravity)
    assert T[3] == pytest.approx(2 * 0.020 / 0.008, rel=0.02)
    # ABD: 2 N sideways at the tip, reach = offset + 90 mm, no gravity
    assert T[0] == pytest.approx(2 * (0.006 + 0.090) / 0.008, rel=1e-6)
    # joints <-> drive round trip
    q = np.radians([10, 40, 50, 30])
    assert np.allclose(f.joints_from_drive(f.drive_from_joints(q)), q)


def test_eyelet_on_axis_has_no_length_change():
    assert eyelet_length_change(math.radians(20), 0.0) == pytest.approx(0.0, abs=1e-12)
    d = eyelet_length_change(math.radians(20), 0.5e-3)
    assert abs(d) == pytest.approx(0.5e-3 * math.sin(math.radians(20)), rel=0.05)


def test_one_x_stage_gives_about_400_deg_per_s(cfg):
    w = rpm(cfg["drive"]["shaft_rpm"])
    outs = make_outputs(cfg, 0.008, w, math.radians(400))
    for o in outs.values():
        assert math.degrees(o.g * w * o.shaft_scale) == pytest.approx(405, abs=10)


def test_rest_to_rest_reaches_target_and_respects_limits(cfg):
    mot = DCMotor.from_config(cfg["parts"]["motor"])
    mv = rest_to_rest(mot, 18, 0.9, 1e-4, 0.05, 3.0, 12.0, 15.0, rpm(430))
    assert mv.ok
    assert mv.i_peak <= 15.0 + 1e-9
    assert mv.w_peak <= rpm(430) + 1e-6
    # a lower current limit can only be slower
    assert rest_to_rest(mot, 18, 0.9, 1e-4, 0.05, 3.0, 12.0, 8.0, rpm(430)).t > mv.t
