"""MJCF of the on/off revolver finger, stage A (spec 5.2). Units: m, rad.

Frame: the forearm axis is x (elbow at -x, wrist at x_wrist), the finger points
along +x from the ABD axis at the origin. The cross-section is (y, z); a part at
angle a and radius r sits at (r cos a, r sin a). Modules at 0/90/180/270 deg
drive ABD/MCP/PIP/DIP.

Dynamic chain (forces computed):
  ring      hinge, armature = rotor J * G^2 + J_ring, 'general' actuator = DC motor
  inp_j     = ring * r_ring / r_small (equality, always on)
  out_j     ON: = c0 + inp_j ; OFF: = c0 (fixed to the case). eq_active toggles them.
  drum_j    = out_j / N2
  sl_j_t/b  = -/+ r_drum * drum_j : sliders that stand for the strand reeled on
            the drum (exact length change r * angle, no wrapping needed). They carry
            50 g of armature; at the drum that is 2 x 0.05 x r^2 = 2.5e-6 kg m^2,
            1/6000 of the rotor. All equalities use solimp d ~ 1 (sim.yaml eq_solimp):
            with the default d = 0.95 the tendon spring stretches the chain of soft
            equalities by tens of mm.
  tendons   spatial: slider -> wrist guide -> palm -> finger pulleys; a spring with
            a dead band (rope), stiffness E A / L = the series spring.
  finger    4 hinges with range, damping, gravity.
Kinematic (set from rules each step): writer motor, G1/G2, Geneva driver and
star (turret), cam, push rod, latch buttons, bell cranks, sleeves, layshaft.
"""
from __future__ import annotations

import math

import numpy as np

from . import shapes
from .drive import size_ring
from .finger import Finger
from .finger_mech import FingerMech
from .geneva import Geneva
from .motor import DCMotor, general_actuator_params
from .writer import Cam

MM = 1e-3
ORANGE = "0.93 0.52 0.08"
GREY = "0.62 0.63 0.66"
BLUE = "0.16 0.38 0.78"
SKIN = "0.96 0.95 0.93"


def P(r, deg):
    a = math.radians(deg)
    return r * math.cos(a), r * math.sin(a)


def f(x):
    return f"{x:.6g}"


def axial(cfg):
    """Centre x and length of each layer (keys pm gh xfer wm g12 f1 ring f2 drum)."""
    fa = cfg["forearm"]
    keys = ["pm", "gh", "xfer", "wm", "g12", "f1", "ring", "f2", "drum"]
    s, out = 0.0, {}
    for k, it in zip(keys, fa["axial"]):
        out[k] = (s, s + it["length"])
        s += it["length"] + fa["gap_between_layers"]
    total = s - fa["gap_between_layers"]
    x_w = cfg["sim"]["x_wrist"]
    return {k: (x_w - (total - a) * MM, x_w - (total - b) * MM) for k, (a, b) in out.items()}, x_w - total * MM


def build(cfg: dict):
    sim = cfg["sim"]
    dt = sim["dt"]
    fin = Finger.from_config(cfg["finger"])
    mod, wr, parts, drv = cfg["module"], cfg["writer"], cfg["parts"], cfg["drive"]
    mot = DCMotor.from_config(parts["power_motor"])
    eta = drv["reduction"]["efficiency"]
    rg = mod["ring_gear"]
    rings = next(s for s in size_ring([rg["module"]], mod["center_radius"], rg["pitch_radius_target"],
                                      mod["pinion_and_input"]["pitch_radius_target"]) if s["ok"])
    m_g, z_r, z_s = rings["m"], rings["z_ring"], rings["z_small"]
    r_r, r_s = rings["r_ring"] * MM, rings["r_small"] * MM
    N2 = mod["drum"]["post_reduction"]
    N = drv["reduction"]["N_total"] or 55
    G_ri = r_r / r_s                                  # input / ring
    G_mr = N * G_ri / N2                              # motor / ring (drum = ring * G_ri / N2)
    r_d = mod["drum"]["radius"] * MM
    rc = mod["center_radius"] * MM
    angs = cfg["forearm"]["angles"]["modules"]
    L, x_back = axial(cfg)
    xc = {k: 0.5 * (a + b) for k, (a, b) in L.items()}
    hl = {k: 0.5 * (b - a) for k, (a, b) in L.items()}
    tc = sim["eq_timeconst_steps"] * dt
    td = parts["tendon"]
    k_ten = td["E_eff"] * math.pi * (td["diameter"] / 2) ** 2 / td["length_per_side"]
    gain, bias = general_actuator_params(mot, G_mr, eta)
    J_mod = sim["module_armature"]                    # inp/out/drum armature (constraint conditioning)
    J_ring = mot.J * G_mr**2 + rg["J"] - len(cfg["forearm"]["angles"]["modules"]) * J_mod * G_ri**2
    gen = Geneva.from_config(wr["geneva"])
    cam_p = Cam.from_config(wr["cam"], lift=wr["cam"]["lift_proposed"])
    shp = []                                          # extruded shapes for the viewer

    def ext(body, outer, holes=(), x=0.0, depth=0.003, rgba=GREY + " 1", name=""):
        shp.append(dict(body=body, outer=np.round(np.asarray(outer), 6).tolist(),
                        holes=[np.round(np.asarray(h), 6).tolist() for h in holes],
                        x=round(x, 6), depth=depth, rgba=[float(v) for v in rgba.split()], name=name))

    def cyl_x(name, r, x0, x1, y=0.0, z=0.0, rgba=GREY + " 1", group=0, mass=None):
        ms = f' mass="{mass}"' if mass is not None else ' mass="0"'
        return (f'<geom name="{name}" type="cylinder" pos="{f((x0 + x1) / 2)} {f(y)} {f(z)}" size="{f(r)} {f((x1 - x0) / 2)}" '
                f'euler="0 90 0" rgba="{rgba}" group="{group}"{ms}/>')

    inert = '<inertial pos="0 0 0" mass="1e-4" diaginertia="1e-9 1e-9 1e-9"/>'

    # ------------------------------------------------------------ static forearm
    x0, x1 = x_back, cfg["sim"]["x_wrist"]
    R_out, R_in = cfg["forearm"]["outer_diameter"] / 2 * MM, cfg["forearm"]["inner_diameter"] / 2 * MM
    pre = sim.get("writer", {}).get("mechanism", "direct") == "preselect"
    # input dog face. Preselect: where the CAD parts put it (cad/build_preselect.py: the module
    # frame's z = 0 is the push-rod plane xc["f2"] + 4 mm, the input disc's face is at z = module_parts.input_disc.z[1])
    x_dog = (xc["f2"] + 0.004 + wr["preselect"]["module_parts"]["input_disc"]["z"][1] * MM) if pre else L["f2"][0] + 0.010
    st = [cyl_x("casing", R_out, x0, x1, rgba="0.80 0.82 0.86 0.10", group=1)]
    st.append(cyl_x("pmotor", parts["power_motor"]["body_diameter_mm"] / 2 * MM, *L["pm"], rgba="0.72 0.72 0.75 1", group=3))
    st.append(cyl_x("gearhead", 0.018, *L["gh"], rgba=ORANGE + " 0.85", group=3))
    wm = parts["writer_motor"]["body_mm"]
    st.append(f'<geom name="wmotor" type="box" pos="{f(xc["wm"])} 0 0" size="{f(hl["wm"])} {wm[0] / 2 * MM} {wm[1] / 2 * MM}" rgba="{BLUE} 1" group="3"/>')
    st.append(cyl_x("wristplate", R_in - 0.0005, L["drum"][1] - 0.002, L["drum"][1], rgba="0.7 0.72 0.75 0.5", group=1))
    st.append(cyl_x("bulkhead", R_in - 0.0005, L["f2"][0] - 0.0015, L["f2"][0] - 0.0003, rgba="0.7 0.72 0.75 0.25", group=1))
    for j, a in enumerate(angs):
        y, z = P(rc, a)
        st.append(cyl_x(f"modcase_{j}", mod["diameter"] / 2 * MM, L["f2"][0], L["f2"][1], y, z, rgba=GREY + " 0.28", group=4))
        xd = x_dog
        st.append(cyl_x(f"casedog_{j}", 0.0075, xd + 0.0074, xd + 0.0094, y, z, rgba="0.45 0.46 0.5 1", group=4))
    # wrist eyelets for the strands (sites): on the line the strand leaves its guide pulley (orf/finger_mech.py)
    wg_sites, sl_rest = FingerMech(cfg).wrist_sites()
    sites = [f'<site name="{nm}" pos="{f(p[0] * MM)} {f(p[1] * MM)} {f(p[2] * MM)}" size="0.0006" rgba="0.3 0.3 0.3 1"/>' for nm, p in wg_sites]
    sl_pos = {nm: p for nm, p in sl_rest}

    # ------------------------------------------------------------ power path bodies
    tr = drv["transfer"]
    r_cg, r_lg = tr["module"] * tr["z_center"] / 2 * MM, tr["module"] * tr["z_layshaft"] / 2 * MM
    ly, lz = P(rc, cfg["forearm"]["angles"]["pinion"])
    bodies = []
    bodies.append(f"""<body name="cgear" pos="{f(xc['xfer'])} 0 0">{inert}<joint name="cgear" type="hinge" axis="1 0 0"/></body>""")
    ext("cgear", shapes.gear(tr["z_center"], tr["module"] * MM), [shapes.circle(0.003, 24)], 0, 0.004, ORANGE + " 1")
    bodies.append(f"""<body name="lay" pos="0 {f(ly)} {f(lz)}">{inert}<joint name="lay" type="hinge" axis="1 0 0"/>
      {cyl_x("layshaft", 0.0025, L["xfer"][0], L["ring"][1], rgba=ORANGE + " 1")}</body>""")
    ext("lay", shapes.gear(tr["z_layshaft"], tr["module"] * MM), [], xc["xfer"], 0.004, ORANGE + " 1")
    ext("lay", shapes.gear(z_s, m_g * MM), [], xc["ring"], 0.005, ORANGE + " 1", "pinion")
    bodies.append(f"""<body name="ring" pos="{f(xc['ring'])} 0 0">
      <inertial pos="0 0 0" mass="0.015" diaginertia="1e-6 1e-6 1e-6"/>
      <joint name="ring" type="hinge" axis="1 0 0" armature="{f(J_ring)}" frictionloss="0.002"/></body>""")
    ring_outer = (rings["r_ring"] + 1.25 * m_g + rg["rim"]) * MM
    ext("ring", shapes.circle(ring_outer, 120), [shapes.gear(z_r, m_g * MM, internal=True)[::-1]], 0, 0.006, ORANGE + " 1", "ringgear")

    # ------------------------------------------------------------ modules
    dc = mod["dog_clutch"]
    for j, a in enumerate(angs):
        y, z = P(rc, a)
        ux, uz = math.cos(math.radians(a)), math.sin(math.radians(a))
        bodies.append(f"""<body name="inp_{j}" pos="0 {f(y)} {f(z)}">{inert}
      <joint name="inp_{j}" type="hinge" axis="1 0 0" armature="{f(J_mod)}"/>
      {cyl_x(f"inshaft_{j}", 0.0015, L["ring"][0], x_dog, rgba="0.55 0.55 0.58 1")}
      {cyl_x(f"indog_{j}", 0.0075, x_dog - 0.003, x_dog, rgba=ORANGE + " 1")}
    </body>
    <body name="out_{j}" pos="0 {f(y)} {f(z)}">{inert}
      <joint name="out_{j}" type="hinge" axis="1 0 0" armature="{f(J_mod)}"/>
      {cyl_x(f"outshaft_{j}", 0.003, x_dog + 0.001, L["drum"][0], rgba="0.55 0.55 0.58 1")}
      <body name="slv_{j}" pos="0 0 0">{inert}<joint name="slv_{j}" type="slide" axis="1 0 0"/>
        {cyl_x(f"sleeve_{j}", 0.0072, x_dog - 0.001, x_dog + 0.0052, rgba="0.35 0.36 0.4 1")}
        <geom name="slvmark_{j}" type="box" pos="{f(x_dog + 0.0021)} 0 0.0072" size="0.003 0.0008 0.0006" rgba="1 1 1 1" mass="0"/>
      </body>
    </body>
    <body name="drum_{j}" pos="0 {f(y)} {f(z)}">{inert}
      <joint name="drum_{j}" type="hinge" axis="1 0 0" armature="{f(J_mod)}" frictionloss="{mod['drum']['bearing_torque']}"/>
      {cyl_x(f"drum_{j}", r_d, L["drum"][0] + 0.002, L["drum"][0] + 0.014, rgba="0.86 0.86 0.84 1")}
      <geom name="drummark_{j}" type="box" pos="{f(L['drum'][0] + 0.008)} 0 {f(r_d)}" size="0.006 0.0007 0.0006" rgba="0.15 0.15 0.15 1" mass="0"/>
    </body>""")
        ext(f"inp_{j}", shapes.gear(z_s, m_g * MM), [shapes.circle(0.0015, 16)], xc["ring"], 0.005, ORANGE + " 1", f"input_{j}")
        for tag in ("t", "b"):
            px, py, pz = sl_pos[f"sl_{j}_{tag}"]
            bodies.append(f"""<body name="sl_{j}_{tag}" pos="{f(px * MM)} {f(py * MM)} {f(pz * MM)}">
      <inertial pos="0 0 0" mass="1e-3" diaginertia="1e-9 1e-9 1e-9"/>
      <joint name="sl_{j}_{tag}" type="slide" axis="1 0 0" armature="0.05"/>
      <site name="sl_{j}_{tag}" pos="0 0 0" size="0.0009" rgba="0.1 0.2 0.5 1"/></body>""")
        # latch button: slides along the radius, its tip faces the centre
        L_ = mod["latch"]
        bx = xc["f2"] + 0.004
        bodies.append(f"""<body name="btn_{j}" pos="{f(bx)} 0 0" euler="{a} 0 0">{inert}
      <joint name="btn_{j}" type="slide" axis="0 1 0"/>
      <geom name="button_{j}" type="box" pos="0 {f((L_['button_off'] + 4) * MM)} 0" size="0.0015 {f(4 * MM)} {f(L_['width'] / 2 * MM)}" rgba="{GREY} 1" mass="0"/>
    </body>
    <body name="bc_{j}" pos="{f(bx + 0.006)} {f((rc - 0.0055) * ux)} {f((rc - 0.0055) * uz)}" euler="{a} 0 0">{inert}
      <joint name="bc_{j}" type="hinge" axis="0 0 1"/>
      <geom name="crankA_{j}" type="box" pos="-0.003 0 0" size="0.003 0.0008 0.0012" rgba="{GREY} 1" mass="0"/>
      <geom name="crankB_{j}" type="box" pos="0 0.003 0" size="0.0008 0.003 0.0012" rgba="{GREY} 1" mass="0"/>
    </body>""")

    # ------------------------------------------------------------ writer
    g12 = wr["gears_G1G2"]
    m12 = g12["module"] * MM
    dy, dz = P(gen.C * MM, cfg["forearm"]["angles"]["driver"])
    pin_local = P(gen.a * MM, cfg["forearm"]["angles"]["driver"] + 180)
    need, _, _ = gen.relief()
    pin_dir = math.radians(cfg["forearm"]["angles"]["driver"] + 180)
    bodies.append(f"""<body name="wshaft" pos="0 0 0">{inert}<joint name="wshaft" type="hinge" axis="1 0 0"/>
      {cyl_x("cshaft", 0.0015, L["wm"][1], xc["f2"] + 0.006, rgba="0.2 0.2 0.22 1")}
      <geom name="wmark" type="box" pos="{f(L['wm'][1] + 0.002)} 0 0.003" size="0.0012 0.0005 0.0015" rgba="1 1 1 1" mass="0"/>
    </body>
    <body name="g1" pos="{f(xc['g12'] - 0.002)} 0 0">{inert}<joint name="g1" type="hinge" axis="1 0 0"/></body>
    <body name="drv" pos="0 {f(dy)} {f(dz)}">{inert}<joint name="drv" type="hinge" axis="1 0 0"/>
      {cyl_x("drvshaft", 0.0015, L["g12"][0], L["f1"][0] + 0.004, rgba="0.2 0.2 0.22 1")}
      <geom name="pin" type="cylinder" pos="{f(L['f1'][0] + 0.0045)} {f(pin_local[0])} {f(pin_local[1])}" size="0.0015 0.0025" euler="0 90 0" rgba="{BLUE} 1" mass="0"/>
    </body>
    <body name="turret" pos="0 0 0">{inert}<joint name="turret" type="hinge" axis="1 0 0"/>
      <body name="rod" pos="{f(xc['f2'] + 0.004)} 0 0">{inert}<joint name="rod" type="slide" axis="0 1 0"/>
        <geom name="pushrod" type="box" pos="0 {f((cam_p.r_base + 12.0) / 2 * MM)} 0" size="0.0015 {f((12.0 - cam_p.r_base) / 2 * MM)} 0.0015" rgba="0.05 0.25 0.85 1" mass="0"/>
      </body>
    </body>
    <body name="cam" pos="{f(xc['f2'] + 0.004)} 0 0">{inert}<joint name="cam" type="hinge" axis="1 0 0"/></body>""")
    ext("g1", shapes.gear(g12.get("teeth_G1", g12["teeth"]), m12), [shapes.circle(0.00325, 24)], 0, 0.005, BLUE + " 1", "G1")
    ext("drv", shapes.gear(g12.get("teeth_G2", g12["teeth"]), m12), [], xc["g12"] + 0.002 - dy * 0, 0.005, BLUE + " 1", "G2")
    # ratchet + crank arm + lock disc (driver frame: the body origin is the driver centre)
    ext("drv", shapes.gear(wr["ratchet"]["teeth"], 1.2 * MM), [], L["g12"][1] - 0.002, 0.003, "0.3 0.45 0.8 1", "ratchet")
    a_pin = pin_dir
    w = 2.7 * MM
    ca, sa = math.cos(a_pin), math.sin(a_pin)
    arm = np.array([[-w * sa, w * ca], [gen.a * MM * ca - w * sa, gen.a * MM * sa + w * ca],
                    [gen.a * MM * ca + w * sa, gen.a * MM * sa - w * ca], [w * sa, -w * ca]])
    ext("drv", arm, [], L["f1"][0] + 0.0015, 0.003, BLUE + " 1", "crank")
    ext("drv", shapes.wedge(gen.r_lock * MM, a_pin - need, a_pin + need), [], L["f1"][0] + 0.0055, 0.004, "0.35 0.55 0.9 1", "lockdisc")
    so, sh = shapes.star(gen, MM, cfg["forearm"]["angles"]["driver"], wr["geneva"]["star_bore"] / 2)
    ext("turret", so, sh, L["f1"][0] + 0.0055, 0.004, BLUE + " 1", "star")
    tc_ = wr["turret"]
    o, h = shapes.annulus(tc_["cup_outer"] * MM, tc_["cup_inner"] * MM)
    x_cup0, x_cup1 = L["f1"][0] + 0.0075, xc["f2"] + 0.008
    ext("turret", o, h, 0.5 * (x_cup0 + x_cup1), x_cup1 - x_cup0, "0.45 0.62 0.95 0.35", "cup")
    ext("cam", shapes.cam(cam_p, MM), [shapes.circle(0.0015, 16)], 0, 0.004, "0.25 0.5 1 1", "cam")
    if sim.get("writer", {}).get("mechanism", "direct") == "preselect":
        # commit plungers (between the modules) and the shared commit ring (writer.preselect)
        ps = wr["preselect"]
        pp, rgc = ps["plunger"], ps["ring"]
        z0, z1 = rgc["z"]
        xr = xc["f2"] + 0.004 + 0.5 * (z0 + z1) * MM
        bodies.append(f"""<body name="cring" pos="{f(xr)} 0 0">{inert}<joint name="cring" type="hinge" axis="1 0 0"/></body>""")
        ext("cring", shapes.valley_ring(rgc["r_outer"] * MM, 0.0, angs, [0, 1, 2, 3]),   # plain ring here: the exact parts are in cad/build_preselect.py
            [shapes.circle(rgc["r_inner"] * MM, 96)[::-1]], 0, (z1 - z0) * MM, "0.85 0.2 0.75 1", "commitring")
        for k, a in enumerate(angs):
            ap = a + 180 / len(angs)
            bodies.append(f"""<body name="cpl_{k}" pos="{f(xc['f2'] + 0.004)} 0 0" euler="{ap} 0 0">{inert}
      <joint name="cpl_{k}" type="slide" axis="0 1 0"/>
      <geom name="plunger_{k}" type="box" pos="0 {f((pp['rest'] + 3) * MM)} 0" size="0.0015 {f(3 * MM)} {f(pp['width'] / 2 * MM)}" rgba="0.85 0.2 0.75 1" mass="0"/>
      <geom name="plungerlug_{k}" type="box" pos="{f(-0.0025)} {f((pp['rest'] + 1.5) * MM)} {f(1.2 * MM)}" size="0.0015 0.0008 0.0008" rgba="0.85 0.2 0.75 1" mass="0"/>
    </body>""")

    # ------------------------------------------------------------ finger (orf/finger_mech.py: the same geometry as cad/build_finger.py)
    names = fin.names
    rng = np.degrees(fin.q_range)
    lens = fin.lengths
    FM = FingerMech(cfg)
    fS, fW, fT = FM.build()
    fme = cfg["finger"]["mech"]
    sg = fme["segments"]

    def ss(body, ind):
        return "".join(f'\n{ind}<site name="{nm}" pos="{f(p[0] * MM)} {f(p[1] * MM)} {f(p[2] * MM)}" size="0.0004" rgba="0.2 0.2 0.2 0.6"/>'
                       for nm, p in fS[body])

    def wraps(body, ind):
        out = ""
        for w in fW[body]:
            e = {"z": "", "y": 'euler="90 0 0"'}[w["axis"]]
            p = w["pos"]
            out += (f'\n{ind}<geom name="{w["name"]}" type="cylinder" pos="{f(p[0] * MM)} {f(p[1] * MM)} {f(p[2] * MM)}" '
                    f'size="{f(w["r"] * MM)} {f(w["half"] * MM)}" {e} rgba="0.9 0.6 0.2 0.35" contype="0" conaffinity="0" mass="0" group="2"/>')
        return out

    def seg(name, x0_, x1_, W_, H_, mass):
        return (f'<geom name="{name}" type="box" pos="{f((x0_ + x1_) / 2)} 0 0" size="{f((x1_ - x0_) / 2)} {f(W_ * MM)} {f(H_ * MM)}" '
                f'rgba="{SKIN} 1" mass="{mass}"/>')

    A = fin.abd_offset
    finger = f"""
    <geom name="palm" type="box" pos="-0.032 0 -0.0015" size="0.0295 0.011 0.0123" rgba="{SKIN} 0.55" group="5"/>{ss("world", "    ")}
    <body name="yoke" pos="0 0 0">
      <joint name="{names[0]}" type="hinge" axis="0 0 1" range="{rng[0,0]} {rng[0,1]}" limited="true" damping="0.002" armature="1e-6"/>
      {seg("yoke_g", 0.0015, A - 0.004, 7.9, sg["yoke"]["H"], fin.masses[0])}{wraps("yoke", "      ")}{ss("yoke", "      ")}
      <body name="prox" pos="{f(A)} 0 0">
        <joint name="{names[1]}" type="hinge" axis="0 -1 0" range="{rng[1,0]} {rng[1,1]}" limited="true" damping="0.002" armature="1e-6"/>
        {seg("prox_g", 0.009, lens[1] - 0.006, sg["prox"]["W"], sg["prox"]["H"], fin.masses[1])}{wraps("prox", "        ")}{ss("prox", "        ")}
        <body name="mid" pos="{f(lens[1])} 0 0">
          <joint name="{names[2]}" type="hinge" axis="0 -1 0" range="{rng[2,0]} {rng[2,1]}" limited="true" damping="0.001" armature="1e-6"/>
          {seg("mid_g", 0.009, lens[2] - 0.006, sg["mid"]["W"], sg["mid"]["H"], fin.masses[2])}{wraps("mid", "          ")}{ss("mid", "          ")}
          <body name="dist" pos="{f(lens[2])} 0 0">
            <joint name="{names[3]}" type="hinge" axis="0 -1 0" range="{rng[3,0]} {rng[3,1]}" limited="true" damping="0.001" armature="1e-6"/>
            {seg("dist_g", 0.009, lens[3] - 0.001, sg["dist"]["W"], sg["dist"]["H"], fin.masses[3])}{wraps("dist", "            ")}{ss("dist", "            ")}
            <site name="tip" pos="{f(lens[3])} 0 0" size="0.0006" rgba="0.2 0.2 0.2 0.6"/>
          </body>
        </body>
      </body>
    </body>"""

    # ------------------------------------------------------------ tendons
    tendons = []
    for j in range(fin.n):
        for tag in ("t", "b"):
            path = []
            for el in fT[(j, tag)]:
                path.append(f'<site site="{el[1]}"/>' if el[0] == "site" else f'<geom geom="{el[1]}" sidesite="{el[2]}"/>')
            tendons.append(f'    <spatial name="ten_{j}_{tag}" stiffness="{f(k_ten)}" damping="{sim["tendon"]["damping"]}" '
                           f'springlength="0 1" width="0.0004" rgba="0.08 0.16 0.55 1">\n      ' + "\n      ".join(path) + "\n    </spatial>")

    # ------------------------------------------------------------ equalities
    sr = f'solref="{f(tc)} 1" solimp="{" ".join(str(v) for v in sim["eq_solimp"])}"'
    eqs = []
    for j in range(fin.n):
        eqs += [f'<joint name="gear_{j}" joint1="inp_{j}" joint2="ring" polycoef="0 {f(G_ri)} 0 0 0" {sr}/>',
                f'<joint name="on_{j}" joint1="out_{j}" joint2="inp_{j}" polycoef="0 1 0 0 0" active="false" {sr}/>',
                f'<joint name="off_{j}" joint1="out_{j}" polycoef="0 0 0 0 0" {sr}/>',
                f'<joint name="n2_{j}" joint1="drum_{j}" joint2="out_{j}" polycoef="0 {f(1 / N2)} 0 0 0" {sr}/>',
                f'<joint name="slt_{j}" joint1="sl_{j}_t" joint2="drum_{j}" polycoef="0 {f(-r_d)} 0 0 0" {sr}/>',
                f'<joint name="slb_{j}" joint1="sl_{j}_b" joint2="drum_{j}" polycoef="0 {f(r_d)} 0 0 0" {sr}/>']

    V = parts["supply"]["V_max"]
    xml = f"""<mujoco model="onoff_revolver_finger">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{dt}" integrator="implicitfast" gravity="0 0 -9.81"><flag contact="disable"/></option>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <worldbody>
    <light pos="0 -0.4 0.5" dir="0 0.6 -0.8"/>
    {chr(10).join('    ' + s for s in st)}
    {chr(10).join('    ' + s for s in sites)}
    {chr(10).join('    ' + b for b in bodies)}{finger}
  </worldbody>
  <tendon>
{chr(10).join(tendons)}
  </tendon>
  <equality>
    {chr(10).join('    ' + e for e in eqs)}
  </equality>
  <actuator>
    <general name="motor" joint="ring" gaintype="fixed" biastype="affine" gainprm="{f(gain)}" biasprm="0 0 {f(bias)}" ctrllimited="true" ctrlrange="{-V} {V}"/>
  </actuator>
</mujoco>
"""
    meta = dict(n=fin.n, names=names, N=N, N2=N2, G_ri=G_ri, G_mr=G_mr, r_drum=r_d, r_joint=float(fin.r[1]),
                k_tendon=k_ten, gain=gain, bias=bias, eta=eta, motor=mot, J_ring=J_ring, layers=L,
                z_ring=z_r, z_small=z_s, r_lay_gear=r_lg, r_c_gear=r_cg, shapes=shp, cam=cam_p, geneva=gen,
                module_angles=angs, x_back=x_back)
    return xml, meta
