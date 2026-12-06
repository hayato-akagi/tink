"""Shared helpers for the event-model experiments."""
from __future__ import annotations

import itertools
import math

import numpy as np

from fmf import linear
from fmf.eventsim import Drive, EventSim, beats_in
from fmf.params import Derived, load_config

Q_MID = np.radians([45.0, 50.0, 40.0])


def make(over=None, **kw) -> Derived:
    return Derived(load_config(overrides=over), **kw)


def kick_hold_drives(d, channels, t_on=0.0, t_off=math.inf, plan=None, hold_factor=None):
    freqs, a, kick, hold = plan or linear.drive_plan(d)
    if hold_factor is not None:
        hold = a * hold_factor
    return [Drive(k, t_on, t_off, amp=kick[k], hold=hold[k]) for k in channels]


def rate(r, k, f, t0, t1):
    """Moved beats per (2 * cycles) in [t0, t1]; 1.0 = one tooth per ring cycle."""
    return beats_in(r, k, t0, t1, moved_only=False) / ((t1 - t0) * 2 * f)


def run_single(d, k, T=1.5, plan=None, hold_factor=None, **kw):
    freqs = (plan or linear.drive_plan(d))[0]
    sim = EventSim(d, np.zeros(d.n_ch), kick_hold_drives(d, [k], plan=plan, hold_factor=hold_factor),
                   freqs=freqs, q0=kw.pop("q0", Q_MID), record_every=kw.pop("record_every", 8), **kw)
    return sim.run(T)


def single_all(d, T=1.5, plan=None, hold_factor=None):
    plan = plan or linear.drive_plan(d)
    freqs = plan[0]
    out = []
    for k in range(d.n_ch):
        r = run_single(d, k, T, plan, hold_factor)
        m = r.t >= T - 0.5
        amps = [math.degrees(np.abs(r.phi[m, j]).max()) for j in range(d.n_ch)]
        others = [amps[j] for j in range(d.n_ch) if j != k]
        mis = int(sum(r.beats[j] for j in range(d.n_ch) if j != k))
        out.append(dict(ch=k, rate=rate(r, k, freqs[k], T - 0.5, T), amp=amps[k], max_other=max(others),
                        misfeeds=mis, t_hold=r.drives[0].t_hold, V_max=float(r.V_cmd.max()),
                        I_max=float(np.abs(r.i).max()), w_min=r.w_min))
    return out


def pairs_all(d, T=1.5, plan=None, hold_factor=None, clip=True):
    plan = plan or linear.drive_plan(d)
    freqs = plan[0]
    rows = []
    for a, b in itertools.combinations(range(d.n_ch), 2):
        sim = EventSim(d, np.zeros(d.n_ch), kick_hold_drives(d, [a, b], plan=plan, hold_factor=hold_factor),
                       freqs=freqs, q0=Q_MID, record_every=16, clip=clip)
        r = sim.run(T)
        mis = int(sum(r.beats[j] for j in range(d.n_ch) if j not in (a, b)))
        rows.append(dict(a=a, b=b, misfeeds=mis, rate_a=rate(r, a, freqs[a], T - 0.5, T),
                         rate_b=rate(r, b, freqs[b], T - 0.5, T), V_cmd_max=float(r.V_cmd.max()),
                         I_max=float(np.abs(r.i).max()), clip=r.clipped_frac))
    return rows


def summarize_pairs(rows):
    return dict(misfeeds=sum(r["misfeeds"] for r in rows),
                min_rate=min(min(r["rate_a"], r["rate_b"]) for r in rows),
                V_cmd_max=max(r["V_cmd_max"] for r in rows), I_max=max(r["I_max"] for r in rows),
                bad=[(r["a"], r["b"], r["misfeeds"], round(r["rate_a"], 2), round(r["rate_b"], 2))
                     for r in rows if r["misfeeds"] or min(r["rate_a"], r["rate_b"]) < 0.9])
