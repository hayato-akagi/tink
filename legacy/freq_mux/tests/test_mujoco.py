import math

import numpy as np
import pytest

from experiments.mujoco_1ch import dwell, one_channel
from fmf import linear
from fmf.eventsim import EventSim
from fmf.mjsim import MjSim
from fmf.params import Derived, load_config


@pytest.fixture(scope="module")
def d1():
    return one_channel()


@pytest.mark.parametrize("f", [10.0, 15.0, 60.0])
def test_mujoco_frf_matches_linear(d1, f):
    om, phi, _ = linear.frf(d1, [f])
    wm, pm = dwell(MjSim, d1, f, settle=0.5)
    assert wm == pytest.approx(abs(om[0]) * 0.5, rel=0.05)
    assert pm == pytest.approx(abs(phi[0, 0]) * 0.5, rel=0.05)


def test_six_channel_mujoco_builds_and_matches():
    d = Derived(load_config())
    a, _, _ = linear.required_amplitudes(d)
    from fmf.eventsim import Drive
    rn = EventSim(d, a, [Drive(3, 0.0)], escapement=False, clip=False).run(0.6)
    rm = MjSim(d, a, [Drive(3, 0.0)], escapement=False, clip=False).run(0.6)
    assert np.abs(rm.phi - rn.phi).max() < 0.02 * np.abs(rn.phi).max()
