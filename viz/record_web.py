"""Record a MuJoCo run of the six-channel bank with the finger for the web viewer.

Scenario: MCP closes, PIP+DIP close together, MCP opens, PIP+DIP open together.
Usage: python -m viz.record_web -> viz/web/data.json (one record per line)
"""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from experiments.common import kick_hold_drives, make
from fmf import linear
from fmf.mjsim import MjSim

OUT = pathlib.Path(__file__).resolve().parent / "web"
SCENARIO = [([4], 0.2, 0.9), ([2, 0], 1.4, 2.2), ([5], 2.7, 3.4), ([3, 1], 3.9, 4.7)]
T_END = 5.4
FPS = 1000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = make()
    plan = linear.drive_plan(d)
    drives = []
    for chans, t_on, t_off in SCENARIO:
        drives += kick_hold_drives(d, chans, t_on=t_on, t_off=t_off, plan=plan)
    q0 = np.radians([10.0, 15.0, 10.0])
    sim = MjSim(d, np.zeros(d.n_ch), drives, freqs=plan[0], finger=True, q0=q0)
    every = max(1, round(1 / (FPS * sim.dt)))
    sim.ev.record_every = every
    r = sim.run(T_END)
    dt_rec = sim.dt * every
    shaft = np.concatenate([[0.0], np.cumsum(0.5 * (r.w[1:] + r.w[:-1]) * dt_rec)])
    # amplitude envelope: max |phi| over the last ring period
    amp = np.zeros_like(r.phi)
    for k in range(d.n_ch):
        win = max(1, int(round(1 / (plan[0][k] * dt_rec))))
        a = np.abs(r.phi[:, k])
        amp[:, k] = [a[max(0, i - win):i + 1].max() for i in range(len(a))]
    on = np.zeros((len(r.t), d.n_ch), bool)
    brake = d.cfg["control"]["brake_cycles"]
    for dr in drives:
        on[:, dr.channel] |= (r.t >= dr.t_on) & (r.t <= dr.t_off + brake / plan[0][dr.channel])
    x = (d.Rm @ r.q.T).T            # collar displacement from q = 0 [m]
    meta = dict(
        dt=dt_rec, n=len(r.t), Z=d.Z, th_deg=math.degrees(d.th), zone_deg=math.degrees(d.zone),
        lead=d.lead, g=d.g_diff, freqs=plan[0].tolist(), ch_joint=d.ch_joint.tolist(), ch_dir=d.ch_dir.tolist(),
        joints=d.joint_names, lengths=d.lengths.tolist(), J_ring=d.J_r.tolist(), rpm=d.Omega * 60 / (2 * math.pi),
        scenario=[dict(ch=c, t_on=a, t_off=b) for c, a, b in SCENARIO], beats=r.beats.tolist(),
        beat_times=[[round(t, 4), int(k)] for t, k, m in r.beat_times if m],
        fields=["shaft", "w", "V", "I", "ring0-5", "amp0-5(deg)", "sleeve lag0-5", "q0-2(deg)", "x0-2(mm)", "on bits"],
    )
    lines = [json.dumps(meta)]
    for i in range(len(r.t)):
        bits = int(sum(1 << k for k in range(d.n_ch) if on[i, k]))
        row = ([round(shaft[i], 4), round(r.w[i], 2), round(r.V[i], 2), round(r.i[i], 2)]
               + [round(v, 5) for v in r.phi[i]] + [round(math.degrees(v), 2) for v in amp[i]]
               + [round(v, 4) for v in r.s[i]] + [round(math.degrees(v), 2) for v in r.q[i]]
               + [round(v * 1e3, 3) for v in x[i]] + [bits])
        lines.append(json.dumps(row))
    (OUT / "data.json").write_text("[\n" + ",\n".join(lines) + "\n]\n")
    print("frames", len(r.t), "beats", r.beats.tolist(), "moved", r.moved.tolist(), "blocked", r.blocked.tolist(),
          "q end deg", np.degrees(r.q[-1]).round(1), "q at", [np.degrees(r.q[int(t / dt_rec)]).round(1).tolist() for t in (1.2, 2.5, 3.7, 5.3)],
          "size KB", (OUT / "data.json").stat().st_size // 1024)


if __name__ == "__main__":
    main()
