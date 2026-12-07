"""MJCF of one finger driven by the stepped gearboxes (provisional, before the CAD).

Layout (m): the finger points along +x from the ABD axis at the origin; the
forearm lies at x < 0. Shapes are simple primitives sized from config; the
printed-part meshes replace them at checkpoint 3.

Mechanics (spec ch. 6):
  shaft      hinge about x, armature = rotor inertia * N^2 (+ shaft), driven by a
             'general' actuator: ctrl = motor voltage, torque = gain V + bias w.
  drum_j     hinge; equality 'stage_j': drum = c0 + c1 * shaft, c1 = stage ratio /
             fixed reduction (* r_drum / r_model, see below). Stop (neutral +
             no-back clutch) = c1 0, c0 = now. Both strands of the loop are tied
             to the drum and wrap it (top strand reels in when the drum turns +).
  tendons    spatial, one per strand: a spring with a dead band (springlength
             = [0, L_rest]) so it only pulls, like a rope; its stiffness is the
             tendon's own (E A / L), i.e. the series spring of spec 4.3.
             Pretension = L(q=0) - L_rest.
             Each joint's own strands wrap a pulley (r = pulley_radius) on
             opposite sides. Strands crossing a proximal joint go through a point
             on its axis line (split pivot, as for ABD): loop length is exactly
             constant and the coupling is 0. (Passing at pass_radius on opposite
             sides is not length-conserving on the concave side unless that strand
             is guided; to be decided at checkpoint 2. analysis/ still uses
             pass_radius.)
  dial_j, carriage, wgear: writer and dials, moved kinematically by the sim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .finger import Finger
from .motor import DCMotor, general_actuator_params

@dataclass
class Layout:
    x_gb: list
    y_drum: list
    z_shaft: float = -0.045
    z_drum: float = -0.012
    r_drum: float = 0.005
    gb_size: tuple = (0.054, 0.044, 0.038)
    y_dial: float = -0.03
    y_writer: float = -0.03
    z_writer: float = -0.045 - 0.023
    guide_x: float = -0.035
    extra: dict = field(default_factory=dict)


def default_layout(n: int) -> Layout:
    x0, dx = -0.075 - 0.06 * (n - 1), 0.06
    x_gb = [x0 + dx * k for k in range(n)]
    y_drum = list(np.linspace(-0.012, 0.012, n))
    return Layout(x_gb=x_gb, y_drum=y_drum)


def _q(axis: str) -> str:
    """euler that turns a cylinder's local z onto the given world axis."""
    return {"x": 'euler="0 90 0"', "y": 'euler="90 0 0"', "z": ""}[axis]


def build(cfg: dict, N: float, dt: float = 2e-4, tendon_k: float | None = None,
          pretension: float = 3.0, tendon_damping: float = 3.0) -> tuple[str, dict]:
    f = Finger.from_config(cfg["finger"])
    mot = DCMotor.from_config(cfg["parts"]["motor"])
    eta = cfg["drive"]["reduction"]["efficiency"]
    out = cfg["output"]["options"][cfg["output"]["selected"]]
    z1, z2 = out["fixed_reduction"]
    red = z2 / z1
    r_d = out["drum_radius"]
    t = cfg["parts"]["tendon"]
    k = tendon_k if tendon_k is not None else t["E_eff"] * math.pi * (t["diameter"] / 2) ** 2 / t["length_per_side"]
    n = f.n
    # The model's drum is larger than the real one (r_d) so that the strand wraps
    # less than 180 deg over the whole stroke (MuJoCo's cylinder wrapping); it turns
    # slower by r_d / r_v, so the strand speed, stroke and force are the real ones.
    r_v = 0.012
    drum_scale = r_d / r_v
    J_drum = 5e-7 / drum_scale**2      # drum + fixed-reduction gear (real ~5e-7), same energy
    m0 = math.radians(25)
    L = default_layout(n)
    L.r_drum = r_d
    gain, bias = general_actuator_params(mot, N, eta)
    sh = cfg["drive"]["shaft"]
    J_shaft = mot.J * N**2 + sh["J_extra"] + n * sh["J_per_gearbox"]
    x_lo, x_hi = min(L.x_gb) - 0.06, max(L.x_gb) + 0.035

    # anchor angles on the drum (measured from +x toward +z; the drum turns +):
    # top strand reels in when the drum turns +, bottom strand pays out
    th_pos = [f.r[j] * max(f.q_range[j, 1], 0) / r_v for j in range(n)]
    th_neg = [f.r[j] * max(-f.q_range[j, 0], 0) / r_v for j in range(n)]
    phi_t = [math.pi / 2 + m0 + th_neg[j] for j in range(n)]
    phi_b = [3 * math.pi / 2 - m0 - th_pos[j] for j in range(n)]

    # ---------------- forearm: frame, motor, shaft, gearboxes, drums, dials, writer
    gbs = []
    for j in range(n):
        x, yd = L.x_gb[j], L.y_drum[j]
        gx, gy, gz = L.gb_size
        gbs.append(f"""
    <geom name="gb_{j}" type="box" pos="{x} 0 {L.z_shaft}" size="{gx/2} {gy/2} {gz/2}" rgba="0.6 0.6 0.6 0.18" group="1"/>
    <body name="drum_{j}" pos="{x} {yd} {L.z_drum}">
      <joint name="drum_{j}" type="hinge" axis="0 -1 0" armature="{J_drum:.4g}" damping="1e-5"/>
      <geom name="drumcyl_{j}" type="cylinder" size="{r_v} 0.004" {_q('y')} rgba="0.85 0.85 0.8 1" mass="0.004"/>
      <geom type="box" pos="0 -0.0042 0" size="{r_v*0.85} 0.0004 0.0012" rgba="0.2 0.2 0.2 1" mass="0"/>
      <site name="anc_{j}_t" pos="{(r_v + 5e-4) * math.cos(phi_t[j]):.6g} 0 {(r_v + 5e-4) * math.sin(phi_t[j]):.6g}" size="0.0006"/>
      <site name="anc_{j}_b" pos="{(r_v + 5e-4) * math.cos(phi_b[j]):.6g} 0 {(r_v + 5e-4) * math.sin(phi_b[j]):.6g}" size="0.0006"/>
    </body>
    <site name="dside_{j}_t" pos="{x - 0.03} {yd} {L.z_drum + 0.03}" size="0.0005" rgba="0 0 0 0"/>
    <site name="dside_{j}_b" pos="{x - 0.03} {yd} {L.z_drum - 0.03}" size="0.0005" rgba="0 0 0 0"/>
    <geom type="box" pos="{x} {yd} {(L.z_drum + L.z_shaft) / 2}" size="0.002 0.002 {abs(L.z_drum - L.z_shaft) / 2 - 0.006}" rgba="0.5 0.5 0.5 0.5" group="1"/>
    <body name="dial_{j}" pos="{x} {L.y_dial} {L.z_shaft}">
      <joint name="dial_{j}" type="hinge" axis="0 1 0" damping="1"/>
      <geom type="cylinder" size="0.007 0.003" {_q('y')} rgba="0.15 0.15 0.15 1" mass="0.002"/>
      <geom type="box" pos="0 -0.0035 0.005" size="0.0012 0.0008 0.002" rgba="1 1 1 1" mass="0"/>
    </body>""")
    shaft_marks = "".join(
        f'\n      <geom type="cylinder" pos="{x} 0 0" size="0.0062 0.003" {_q("x")} rgba="0.75 0.7 0.55 1" mass="0"/>'
        f'\n      <geom type="box" pos="{x} 0 0.0062" size="0.003 0.001 0.001" rgba="0.1 0.1 0.1 1" mass="0"/>'
        for x in L.x_gb)
    forearm = f"""
    <geom name="frame" type="box" pos="{(x_lo + x_hi) / 2} 0 {L.z_shaft - 0.03}" size="{(x_hi - x_lo) / 2} 0.04 0.002" rgba="0.7 0.72 0.75 0.35" group="1"/>
    <geom name="motor" type="cylinder" pos="{x_lo - 0.03} 0 {L.z_shaft}" size="0.0179 0.025" {_q('x')} rgba="0.75 0.75 0.78 1" group="1"/>
    <geom name="reduction" type="box" pos="{x_lo + 0.004} 0 {L.z_shaft}" size="0.006 0.02 0.02" rgba="0.5 0.5 0.55 0.6" group="1"/>
    <body name="shaft" pos="0 0 {L.z_shaft}">
      <joint name="shaft" type="hinge" axis="1 0 0" armature="{J_shaft:.6g}" frictionloss="{sh['bearing_torque']}"/>
      <geom type="cylinder" pos="{(x_lo + x_hi) / 2} 0 0" size="0.003 {(x_hi - x_lo) / 2}" {_q('x')} rgba="0.55 0.55 0.6 1" mass="0.01"/>{shaft_marks}
    </body>{''.join(gbs)}
    <geom name="rail" type="box" pos="{(x_lo + x_hi) / 2} {L.y_writer - 0.006} {L.z_writer - 0.012}" size="{(x_hi - x_lo) / 2} 0.003 0.002" rgba="0.4 0.4 0.4 0.6" group="1"/>
    <body name="carriage" pos="{L.x_gb[0]} {L.y_writer - 0.006} {L.z_writer}">
      <joint name="carriage" type="slide" axis="1 0 0" damping="1"/>
      <geom type="box" pos="0 0 -0.006" size="0.012 0.008 0.006" rgba="0.2 0.35 0.8 0.9" mass="0.01"/>
      <body name="wgear" pos="0 0.006 0">
        <joint name="wgear" type="hinge" axis="0 1 0" damping="1"/>
        <geom type="cylinder" size="0.016 0.0025" {_q('y')} rgba="0.25 0.45 0.95 1" mass="0.003"/>
        <geom type="box" pos="0 0 0.0155" size="0.0035 0.0028 0.0015" rgba="1 1 1 1" mass="0"/>
      </body>
    </body>"""

    # ---------------- finger (ABD yoke -> proximal -> middle -> distal)
    names = f.names
    rng = np.degrees(f.q_range)
    R, rp = f.r, f.r_pass
    lens = f.lengths
    seg_r = [0.0, 0.0085, 0.0075, 0.0065]
    zc = R[1]            # eyelets on the ABD axis line and palm guides, at the pulley radius
    zv = 0.75 * rp       # via points along the bones (inside the pass radius, so the strand wraps it)
    wrap_margin = math.radians(25)
    sides = {+1: "t", -1: "b"}

    def anchor(j, s, rr):
        """Where strand s of joint j is tied to its pulley: past the tangent point by
        (range + margin) for the pulling side, by the margin for the other side."""
        lo, hi = f.q_range[j]
        if f.flex[j]:
            ang = (math.pi / 2 - hi - wrap_margin) if s > 0 else (-math.pi / 2 + wrap_margin)
        else:
            ang = s * (math.pi / 2 - hi - wrap_margin)
        return rr * math.cos(ang), rr * math.sin(ang)

    def wrapcyl(name, r, axis, half=0.0035, rgba="0.9 0.6 0.2 0.35"):
        return f'<geom name="{name}" type="cylinder" size="{r} {half}" {_q(axis)} rgba="{rgba}" contype="0" conaffinity="0" mass="0" group="2"/>'

    def sites(prefix, items):
        return "".join(f'\n{prefix}<site name="{nm}" pos="{p[0]:.5g} {p[1]:.5g} {p[2]:.5g}" size="0.0006" rgba="0.2 0.2 0.2 0.6"/>' for nm, p in items)

    finger = f"""
    <geom name="palm" type="box" pos="-0.03 0 0" size="0.03 0.012 0.008" rgba="0.95 0.85 0.75 0.35" group="1"/>{sites('    ', [(f'guide_f{s}', (L.guide_x, 0, s * zc)) for s in (1, -1)] + [(f'guide_a{s}', (L.guide_x, s * R[0], 0)) for s in (1, -1)])}
    <body name="yoke" pos="0 0 0">
      <joint name="{names[0]}" type="hinge" axis="0 0 1" range="{rng[0,0]} {rng[0,1]}" limited="true" damping="0.002" armature="1e-6"/>
      <geom type="box" pos="{f.abd_offset/2} 0 0" size="{f.abd_offset/2 + 0.002} 0.007 0.007" rgba="0.95 0.85 0.75 1" mass="{f.masses[0]}"/>
      {wrapcyl('pul_0', R[0], 'z', 0.004)}{sites('      ', [('side_0p', (0, 0.02, 0)), ('side_0n', (0, -0.02, 0)), ('end_0p', (*anchor(0, 1, R[0] + 0.0005), 0)), ('end_0n', (*anchor(0, -1, R[0] + 0.0005), 0)), ('eye_t', (0, 0, zc)), ('eye_b', (0, 0, -zc)), ('yvia_t', (f.abd_offset - 0.003, 0, zv)), ('yvia_b', (f.abd_offset - 0.003, 0, -zv)), ('side_1t', (f.abd_offset, 0, 0.02)), ('side_1b', (f.abd_offset, 0, -0.02))])}
      <body name="prox" pos="{f.abd_offset} 0 0">
        <joint name="{names[1]}" type="hinge" axis="0 -1 0" range="{rng[1,0]} {rng[1,1]}" limited="true" damping="0.002" armature="1e-6"/>
        <geom type="capsule" fromto="0 0 0 {lens[1]} 0 0" size="{seg_r[1]}" rgba="0.95 0.85 0.75 1" mass="{f.masses[1]}"/>
        {wrapcyl('pul_1', R[1], 'y')}{sites('        ', [('end_1t', (anchor(1, 1, R[1] + 0.0005)[0], 0, anchor(1, 1, R[1] + 0.0005)[1])), ('end_1b', (anchor(1, -1, R[1] + 0.0005)[0], 0, anchor(1, -1, R[1] + 0.0005)[1])), ('axis_1', (0, 0, 0)), ('via_1t', (lens[1] / 2, 0, zv)), ('via_1b', (lens[1] / 2, 0, -zv)), ('side_2t', (lens[1], 0, 0.02)), ('side_2b', (lens[1], 0, -0.02))])}
        <body name="mid" pos="{lens[1]} 0 0">
          <joint name="{names[2]}" type="hinge" axis="0 -1 0" range="{rng[2,0]} {rng[2,1]}" limited="true" damping="0.001" armature="1e-6"/>
          <geom type="capsule" fromto="0 0 0 {lens[2]} 0 0" size="{seg_r[2]}" rgba="0.95 0.85 0.75 1" mass="{f.masses[2]}"/>
          {wrapcyl('pul_2', R[2], 'y')}{sites('          ', [('end_2t', (anchor(2, 1, R[2] + 0.0005)[0], 0, anchor(2, 1, R[2] + 0.0005)[1])), ('end_2b', (anchor(2, -1, R[2] + 0.0005)[0], 0, anchor(2, -1, R[2] + 0.0005)[1])), ('axis_2', (0, 0, 0)), ('via_2t', (lens[2] / 2, 0, zv)), ('via_2b', (lens[2] / 2, 0, -zv)), ('side_3t', (lens[2], 0, 0.02)), ('side_3b', (lens[2], 0, -0.02))])}
          <body name="dist" pos="{lens[2]} 0 0">
            <joint name="{names[3]}" type="hinge" axis="0 -1 0" range="{rng[3,0]} {rng[3,1]}" limited="true" damping="0.001" armature="1e-6"/>
            <geom type="capsule" fromto="0 0 0 {lens[3] - seg_r[3]} 0 0" size="{seg_r[3]}" rgba="0.95 0.85 0.75 1" mass="{f.masses[3]}"/>
            {wrapcyl('pul_3', R[3], 'y')}{sites('            ', [('end_3t', (anchor(3, 1, R[3] + 0.0005)[0], 0, anchor(3, 1, R[3] + 0.0005)[1])), ('end_3b', (anchor(3, -1, R[3] + 0.0005)[0], 0, anchor(3, -1, R[3] + 0.0005)[1])), ('tip', (lens[3], 0, 0))])}
          </body>
        </body>
      </body>
    </body>"""

    # ---------------- tendons: two strands per joint
    tendons = []
    for j in range(n):
        for s, tag in sides.items():
            path = [f'<site site="anc_{j}_{tag}"/>', f'<geom geom="drumcyl_{j}" sidesite="dside_{j}_{tag}"/>']
            if j == 0:
                ab = "p" if s > 0 else "n"
                path += [f'<site site="guide_a{s}"/>', f'<geom geom="pul_0" sidesite="side_0{ab}"/>', f'<site site="end_0{ab}"/>']
            else:
                path += [f'<site site="guide_f{s}"/>', f'<site site="eye_{tag}"/>']
                if j > 1:
                    path += [f'<site site="yvia_{tag}"/>']
                for i in range(1, j):
                    # crossing a proximal flexion joint: through a point on its axis line
                    # (split pivot, free centre), so loop length and coupling are exactly 0
                    path += [f'<site site="axis_{i}"/>', f'<site site="via_{i}{tag}"/>']
                path += [f'<geom geom="pul_{j}" sidesite="side_{j}{tag}"/>', f'<site site="end_{j}{tag}"/>']
            # rope = spring with a dead band: pulls only when longer than the rest length
            # (springlength upper value, set after compiling from the lengths at q = 0)
            tendons.append(f'    <spatial name="ten_{j}_{tag}" stiffness="{k:.6g}" damping="{tendon_damping}" '
                           f'springlength="0 1" width="0.0004" rgba="0.9 0.2 0.1 1">\n      '
                           + "\n      ".join(path) + "\n    </spatial>")

    # ---------------- equalities: stage (drum <- shaft)
    tc = 2 * dt
    eqs = [f'    <joint name="stage_{j}" joint1="drum_{j}" joint2="shaft" polycoef="0 0 0 0 0" solref="{tc} 1"/>'
           for j in range(n)]

    xml = f"""<mujoco model="stepped_gear_finger">
  <compiler angle="degree"/>
  <option timestep="{dt}" integrator="implicitfast" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <worldbody>
    <light pos="0 -0.4 0.5" dir="0 0.6 -0.8"/>{forearm}{finger}
  </worldbody>
  <tendon>
{chr(10).join(tendons)}
  </tendon>
  <equality>
{chr(10).join(eqs)}
  </equality>
  <actuator>
    <general name="motor" joint="shaft" gaintype="fixed" biastype="affine" gainprm="{gain:.6g}" biasprm="0 0 {bias:.6g}" ctrllimited="true" ctrlrange="{-mot.V_nom} {mot.V_nom}"/>
  </actuator>
</mujoco>
"""
    meta = dict(n=n, names=names, N=N, red=red, r_drum=r_d, drum_scale=drum_scale, r_drum_model=r_v, k_tendon=k, pretension=pretension,
                layout=L, gain=gain, bias=bias, eta=eta, motor=mot)
    return xml, meta
