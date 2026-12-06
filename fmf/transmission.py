"""Common shaft -> gearbox (stage ratio) -> output (drum or lead screw) -> tendon loop -> joint.

g  = joint speed / shaft speed at the 1x stage
go = joint angle / gearbox-output angle (what a joint encoder on the output sees)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .params import screw_efficiency, screw_torques


@dataclass
class Output:
    key: str
    name: str
    kind: str
    g: float                  # joint / shaft at 1x
    go: float                 # joint / gearbox output
    shaft_scale: float        # shaft speed factor vs nominal shaft_rpm (A2 runs slower)
    eta: float                # efficiency from gearbox output to tendon
    T_per_tension: float      # gearbox output torque per newton of net loop tension [N·m/N]
    backlash_out_rad: float   # lost motion at the gearbox output from the fixed reduction
    nut_backlash_joint: float # lost motion at the joint from the screw nut [rad]
    reduction: float
    cfg: dict


def make_outputs(cfg: dict, r_pulley: float, w_shaft: float, joint_speed_target: float) -> dict:
    ls = cfg["parts"]["lead_screw"]
    half = math.radians(ls["thread_half_angle_deg"])
    gb = cfg["gearbox"]
    out = {}
    for key, c in cfg["output"]["options"].items():
        if c["kind"] == "screw":
            go = ls["lead"] / (2 * math.pi * r_pulley)
            eta = screw_efficiency(ls["lead"], ls["d_mean"], half, ls["mu"]) * c["eta_mesh"]
            T1 = screw_torques(1.0, ls["lead"], ls["d_mean"], half, ls["mu"])[0] / c["eta_mesh"]
            out[key] = Output(key, c["name"], "screw", g=go, go=go, shaft_scale=1.0, eta=eta,
                              T_per_tension=T1, backlash_out_rad=0.0,
                              nut_backlash_joint=ls["nut_backlash"] / r_pulley, reduction=1.0, cfg=c)
        else:
            z1, z2 = c["fixed_reduction"]
            red = z2 / z1
            go = c["drum_radius"] / r_pulley
            g = go / red
            # A2 has no fixed reduction: the shaft must turn slower for the same joint speed
            scale = min(1.0, joint_speed_target / (g * w_shaft)) if red == 1 else 1.0
            eta = c["eta_drum"] * c["eta_mesh"]
            bl = gb["mesh_backlash_mm"] * 1e-3 / (gb["module"] * z2 / 2 * 1e-3) if red > 1 else 0.0
            out[key] = Output(key, c["name"], "drum", g=g, go=go, shaft_scale=scale, eta=eta,
                              T_per_tension=c["drum_radius"] / (red * eta), backlash_out_rad=bl,
                              nut_backlash_joint=0.0, reduction=red, cfg=c)
    return out
