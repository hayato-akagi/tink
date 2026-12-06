"""Generate the MJCF model of the resonator bank from the derived parameters.

Bodies (all hinges about the shaft axis x):
  shaft            hinge 'shaft' to the world. Inertia = everything rigid on the
                   shaft (hubs, nuts, flywheel, gear) ; rotor inertia as armature.
    ring_k         hinge 'ring_k' (relative to the shaft), stiffness K_k, damping C_k
    sleeve_k       hinge 'sleeve_k' (relative to the shaft, positive = ahead;
                   lag s = -q). Inertia J_eff (sleeve + reflected nut).
Equality 'lock_k' (joint, polycoef[0] = reference) holds the sleeve while a
pallet locks; the stage-A escapement in mjsim.py switches it off for a beat.

Motor: if L > 0 the current is integrated outside MuJoCo and the torque is
applied through the 'motor' actuator (ctrl = shaft torque). If L == 0 a
'general' actuator with ctrl = voltage reproduces tau = (eta N Kt/R) V -
(eta N^2 Kt Ke/R) w, as in spec 4.1.

Usage: python -m fmf.mjcf  -> model/freq_mux_1ch.xml, model/freq_mux_6ch.xml
"""
from __future__ import annotations

import pathlib

from .params import Derived, load_config

MODEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "model"


def _inertia(J_axis: float, other: float = 1e-4) -> str:
    return f'diaginertia="{J_axis:.6g} {max(other, J_axis):.6g} {max(other, J_axis):.6g}"'


def build_mjcf(d: Derived, dt: float, *, lock_timeconst_steps: float = 4.0) -> str:
    n = d.n_ch
    J_shaft_body = d.J_shaft - d.J_motor_ref - n * d.J_sleeve   # rotor goes to armature, sleeves are bodies
    tc = lock_timeconst_steps * dt
    rings, eqs = [], []
    colors = ["0.9 0.3 0.3 1", "0.9 0.6 0.2 1", "0.8 0.8 0.2 1", "0.3 0.8 0.3 1", "0.2 0.6 0.9 1", "0.6 0.3 0.9 1"]
    for k in range(n):
        x = 0.03 + 0.05 * k
        rings.append(f"""
      <body name="ring_{k}" pos="{x:.3f} 0 0">
        <joint name="ring_{k}" type="hinge" axis="1 0 0" stiffness="{d.K[k]:.6g}" damping="{d.C[k]:.6g}"/>
        <inertial pos="0 0 0" mass="0.05" {_inertia(d.J_r[k])}/>
        <geom type="cylinder" size="0.025 0.004" euler="0 90 0" rgba="{colors[k % 6]}" contype="0" conaffinity="0" mass="0"/>
        <geom type="box" size="0.003 0.003 0.006" pos="0 0 0.028" rgba="0.1 0.1 0.1 1" contype="0" conaffinity="0" mass="0"/>
      </body>
      <body name="sleeve_{k}" pos="{x + 0.012:.3f} 0 0">
        <joint name="sleeve_{k}" type="hinge" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="0.01" {_inertia(d.J_eff)}/>
        <geom type="cylinder" size="0.015 0.003" euler="0 90 0" rgba="0.7 0.7 0.7 1" contype="0" conaffinity="0" mass="0"/>
        <geom type="box" size="0.002 0.002 0.004" pos="0 0 0.017" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0" mass="0"/>
      </body>""")
        eqs.append(f'    <joint name="lock_{k}" joint1="sleeve_{k}" polycoef="0 0 0 0 0" solref="{tc:.6g} 1"/>')
    length = 0.05 * n + 0.04
    if d.L > 0:
        act = '    <motor name="motor" joint="shaft" gear="1" ctrllimited="false"/>'
    else:
        g = d.eta_gear * d.N * d.Kt / d.R
        b = -d.eta_gear * d.N**2 * d.Kt * d.Ke / d.R
        act = (f'    <general name="motor" joint="shaft" gaintype="fixed" biastype="affine" '
               f'gainprm="{g:.6g}" biasprm="0 0 {b:.6g}" ctrllimited="true" ctrlrange="{d.V_min} {d.V_max}"/>')
    return f"""<mujoco model="freq_mux_{n}ch">
  <compiler angle="radian"/>
  <option timestep="{dt:.6g}" integrator="RK4" gravity="0 0 0">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <light pos="0.2 -0.3 0.4" dir="0 0.6 -0.8"/>
    <body name="shaft" pos="0 0 0">
      <joint name="shaft" type="hinge" axis="1 0 0" armature="{d.J_motor_ref:.6g}"/>
      <inertial pos="0 0 0" mass="0.5" {_inertia(J_shaft_body)}/>
      <geom type="cylinder" size="0.004 {length / 2:.4f}" pos="{length / 2:.4f} 0 0" euler="0 90 0" rgba="0.5 0.5 0.55 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" size="0.035 0.005" pos="-0.01 0 0" euler="0 90 0" rgba="0.3 0.3 0.3 1" contype="0" conaffinity="0" mass="0"/>{''.join(rings)}
    </body>
  </worldbody>
  <equality>
{chr(10).join(eqs)}
  </equality>
  <actuator>
{act}
  </actuator>
</mujoco>
"""


def write_models(dt: float | None = None):
    MODEL_DIR.mkdir(exist_ok=True)
    out = {}
    for n in (1, 6):
        cfg = load_config(overrides={"resonator": {"n_channels": n}})
        d = Derived(cfg)
        step = dt or 1.0 / (cfg["sim"]["points_per_period"] * float(max(d.drive_freqs)))
        path = MODEL_DIR / f"freq_mux_{n}ch.xml"
        path.write_text(build_mjcf(d, step))
        out[n] = path
    return out


if __name__ == "__main__":
    for n, p in write_models().items():
        print(n, p)
