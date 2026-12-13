"""NC-02A: independent NEST 3.10 check of the SpiNNaker deployment constructions.

Option A (built-in neurons only; mathematically equivalent to the ideal T-step network): the C7 soft-reset IF is
re-expressed over the finite horizon T as a *memoryless* threshold unit
(iaf_psc_delta with tau_m -> 0, so V = E_L + this tick's delta input) fed through
delay lines d = 1..T (it sees sum_{k<=tau} W1 a(k) at the evaluation tick of step
tau) and a self-inhibitory projection of weight -theta with delays 1..T-1 (it sees
-theta * N(tau-1)). E_L = theta/2 is v0. The hardware neuron's hard reset has no
effect because the next tick overwrites V. The output is a memoryless unit with
delay lines 1..T that sums theta*W2*s(k) at one readout tick (threshold never hit).
Samples are time-multiplexed with period P; no state reset between samples is
needed because no unit carries state across ticks.

Option B (built-in hard reset): iaf_psc_delta with tau_m -> infinity (non-leaky),
V_reset = 0 and V_min = 0 (the clamp of sPyNNaker IF_trunc_delta), V0 = theta/2;
output = non-leaky integrator. State is set explicitly before each sample.

All weights are float64 and signed (NEST adds negative delta weights directly).
"""
from __future__ import annotations

import numpy as np

H_MS = 1.0
TAU_MEMORYLESS = 1e-3      # exp(-1/1e-3) == 0.0 in float64 -> P33 = 0 exactly
TAU_NONLEAKY = 1e17        # P33 = exp(-1e-17) == 1.0 exactly in float64 -> no leak
V_HUGE = 1e12


def _nest(threads=1):
    import nest
    nest.set_verbosity("M_ERROR")
    nest.ResetKernel()
    nest.SetKernelStatus({"resolution": H_MS, "local_num_threads": threads, "print_time": False})
    return nest


def unrolled_run(w1, theta, w2, trains, period=None, threads=1):
    """Option A in NEST. trains: (T, B, n_in) 0/1.

    Returns (out (B, n_out) = (1/T) sum theta W2 s, spikes (T, B, n_hid)).
    """
    T, B, n_in = trains.shape
    n_hid, n_out = w1.shape[0], w2.shape[0]
    P = period or 4 * T
    if P < 3 * T:
        raise ValueError("period must be >= 3T so stale-tick activity cannot reach the next sample")
    nest = _nest(threads)
    start = 1                                              # spike times must be > 0
    gens = nest.Create("spike_generator", n_in)
    times = [[] for _ in range(n_in)]
    for b in range(B):
        s = start + b * P
        for t in range(T):
            for j in np.flatnonzero(trains[t, b]):
                times[j].append(float(s + t))
    nest.SetStatus(gens, [{"spike_times": tm} for tm in times])
    common = {"tau_m": TAU_MEMORYLESS, "C_m": 1.0, "t_ref": 0.0, "I_e": 0.0, "V_reset": 0.0}
    hid = nest.Create("iaf_psc_delta", n_hid,
                      params={**common, "E_L": theta / 2.0, "V_th": theta, "V_m": theta / 2.0})
    out = nest.Create("iaf_psc_delta", n_out, params={**common, "E_L": 0.0, "V_th": V_HUGE, "V_m": 0.0})
    for d in range(1, T + 1):
        nest.Connect(gens, hid, "all_to_all", {"synapse_model": "static_synapse", "weight": w1, "delay": float(d)})
        nest.Connect(hid, out, "all_to_all",
                     {"synapse_model": "static_synapse", "weight": theta * w2, "delay": float(d)})
    for d in range(1, T):
        nest.Connect(hid, hid, "one_to_one", {"synapse_model": "static_synapse", "weight": -theta, "delay": float(d)})
    rec = nest.Create("spike_recorder")
    nest.Connect(hid, rec)
    mm = nest.Create("multimeter", params={"record_from": ["V_m"], "interval": H_MS})
    nest.Connect(mm, out)
    nest.Simulate(float(start + B * P + 2))

    ev = rec.get("events")
    first_h = hid[0].global_id
    spikes = np.zeros((T, B, n_hid), dtype=bool)
    for tm, gid in zip(ev["times"], ev["senders"]):
        b, off = divmod(int(round(tm)) - start, P)
        tau = off - 1                                       # evaluation tick of step tau = s + tau + 1
        if 0 <= tau < T and b < B:
            spikes[tau, b, gid - first_h] = True
    me = mm.get("events")
    first_o = out[0].global_id
    vout = np.full((B, n_out), np.nan)
    for tm, gid, v in zip(me["times"], me["senders"], me["V_m"]):
        b, off = divmod(int(round(tm)) - start, P)
        if off == T + 1 and b < B:                          # readout tick s + T + 1
            vout[b, gid - first_o] = v
    if np.isnan(vout).any():
        raise RuntimeError("missing output readout samples")
    return vout / T, spikes


def hard_reset_run(w1, theta, w2, trains, v_reset=0.0, clamp=True, threads=1):
    """Option B in NEST (stateful; state set before each sample)."""
    T, B, n_in = trains.shape
    n_hid, n_out = w1.shape[0], w2.shape[0]
    nest = _nest(threads)
    gens = nest.Create("spike_generator", n_in)
    base = {"tau_m": TAU_NONLEAKY, "C_m": 1.0, "t_ref": 0.0, "I_e": 0.0, "E_L": 0.0}
    hid = nest.Create("iaf_psc_delta", n_hid,
                      params={**base, "V_th": theta, "V_reset": v_reset, "V_min": v_reset if clamp else -1e300})
    out = nest.Create("iaf_psc_delta", n_out, params={**base, "V_th": V_HUGE, "V_reset": 0.0})
    nest.Connect(gens, hid, "all_to_all", {"weight": w1, "delay": 1.0})
    nest.Connect(hid, out, "all_to_all", {"weight": theta * w2, "delay": 1.0})
    rec = nest.Create("spike_recorder")
    nest.Connect(hid, rec)
    first_h = hid[0].global_id
    P = T + 3
    spikes = np.zeros((T, B, n_hid), dtype=bool)
    vout = np.zeros((B, n_out))
    for b in range(B):
        now = nest.biological_time
        hid.set(V_m=theta / 2.0)
        out.set(V_m=0.0)
        gens.set([{"spike_times": [now + 1.0 + t for t in range(T) if trains[t, b, j]]} for j in range(n_in)])
        nest.Simulate(float(P))
        vout[b] = out.get("V_m")
        ev = rec.get("events")
        for tm, gid in zip(ev["times"], ev["senders"]):
            tau = int(round(tm - now)) - 2                 # input at now+1+tau arrives at now+2+tau
            if 0 <= tau < T:
                spikes[tau, b, gid - first_h] = True
        rec.n_events = 0
    return vout / T, spikes
