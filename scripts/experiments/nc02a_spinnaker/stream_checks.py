"""NC-02A R2: continuous-stream verification of the A1 construction.

Inputs: the npz written by export_inputs.py (C7 *validation* images and frozen
weights; no test data). Every check compares the continuous tick-by-tick
reference (stream_reference.simulate) with an independent per-sample model
(semantics.unrolled_exact) or with each sample simulated on its own.

Checks
  1. NC-02B set (100 images) x 3 seeds at P = 16: windows, readouts, isolation.
  2. Residual activity outside the intended windows (hidden and output).
  3. Spacing sweep P = T .. 16 (100 images): where contamination starts.
  4. Adversarial sequences: frozen weights with adversarial binary inputs, a
     tightness witness for the bound P >= 3T - 2, random synthetic networks.
  5. All 5,000 validation images x 3 seeds at P = 16: R1 spike-difference count
     against float C7, residual statistics, per-core workload.

Usage: python stream_checks.py INPUTS_NPZ OUT_JSON
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import semantics as sm
import stream_reference as sr

T = 4
P_PLANNED = 16


def trains_of(x):
    return np.stack([np.floor((t + 1) * x + 0.5) - np.floor(t * x + 0.5) for t in range(T)])


def isolated(w1, theta, w2, a):
    out, spk, sats, sh = sm.unrolled_exact(w1, theta, w2, a, sm.worst_case_bounds(w1, theta, w2, a.shape[0], True))
    return out, spk, sats


def per_sample_alone(w1, theta, w2, a, P, b, S0=1):
    """Sample b simulated on its own (same S0), for isolation checks."""
    spec, lay = sr.a1_spec(w1, theta, w2, a[:, b:b + 1], T=a.shape[0], P=P, S0=S0, allow_unsafe_period=True,
                           run_ticks=S0 + P + 3 * a.shape[0] + 2)
    return sr.simulate(spec), lay


def stream(w1, theta, w2, a, P, **kw):
    spec, lay = sr.a1_spec(w1, theta, w2, a, T=a.shape[0], P=P, allow_unsafe_period=True, **kw)
    res = sr.simulate(spec)
    return spec, lay, res, sr.a1_readout(res, lay)


def compare_to_isolated(w1, theta, w2, a, ro):
    out, spk, sats = isolated(w1, theta, w2, a)
    return {"window_spike_mismatches": int((ro["window_spikes"] != spk).sum()),
            "readout_mismatches": int((np.abs(ro["y"] - out) > 0).any(axis=1).sum()),
            "prediction_mismatches": int((ro["pred"] != out.argmax(1)).sum()),
            "isolated_saturations": sats}


def residual_profile(res, lay):
    hs = res.spikes["hidden"]
    offs = {}
    for b in range(lay.B):
        s = lay.start(b)
        seg = hs[s:min(s + lay.P, hs.shape[0])]
        for o in np.flatnonzero(seg.any(axis=1)):
            if not (1 <= o <= lay.T):
                offs[int(o)] = offs.get(int(o), 0) + int(seg[o].sum())
    vo = res.v["output"]
    after = 0
    for b in range(lay.B):
        r = lay.v_readout_tick(b)
        end = min(lay.start(b) + lay.P + 1, vo.shape[0])
        after += int((vo[r + 1:end] != 0).any(axis=1).sum())
    return {"residual_spikes_by_offset_from_sample_start": dict(sorted(offs.items())),
            "max_residual_offset": max(offs) if offs else None,
            "bound_last_possible_offset_2T_minus_1": 2 * lay.T - 1,
            "output_ticks_nonzero_after_readout": after,
            "output_spikes": int(res.spikes["output"].sum()),
            "output_v_max_abs_raw": int(np.abs(vo).max()),
            "output_v_thresh_raw": res.encoded["output"]["v_thresh"]}


def isolation_check(w1, theta, w2, a, res, lay, samples):
    """Stream vs the same sample simulated alone.

    intended: window spikes, output gsyn at start+T+1 and output v at start+T+2.
    full trace (only meaningful for P >= 3T, when a sample has fully drained
    before the next period ends): every hidden spike, hidden inhibitory input,
    output gsyn and output v in the sample's period."""
    bad_int = bad_full = 0
    full_applicable = lay.P >= 3 * lay.T
    for b in samples:
        alone, la = per_sample_alone(w1, theta, w2, a, lay.P, b)
        ro_a = sr.a1_readout(alone, la)
        hs = res.spikes["hidden"]
        win = hs[lay.window_ticks(b)]
        g = (res.gsyn_exc["output"][lay.gsyn_readout_tick(b)] - res.gsyn_inh["output"][lay.gsyn_readout_tick(b)])
        v = res.v["output"][lay.v_readout_tick(b)]
        ok_int = (np.array_equal(win, ro_a["window_spikes"][:, 0]) and np.array_equal(g, ro_a["gsyn_out_raw"][0])
                  and np.array_equal(v, ro_a["v_out_raw"][0]))
        bad_int += int(not ok_int)
        if full_applicable:
            s, s0, P = lay.start(b), la.start(0), lay.P
            span = min(P, hs.shape[0] - s - 1)
            drained = not alone.spikes["hidden"][s0 + P:].any() and not alone.v["output"][s0 + P + 1:].any()
            eq = (np.array_equal(hs[s:s + span], alone.spikes["hidden"][s0:s0 + span])
                  and np.array_equal(res.v["output"][s + 1:s + span + 1], alone.v["output"][s0 + 1:s0 + span + 1])
                  and np.array_equal(res.gsyn_exc["output"][s:s + span], alone.gsyn_exc["output"][s0:s0 + span])
                  and np.array_equal(res.gsyn_inh["hidden"][s:s + span], alone.gsyn_inh["hidden"][s0:s0 + span]))
            bad_full += int(not (eq and drained))
    return {"samples_checked": len(samples), "intended_not_identical_to_alone": bad_int,
            "full_trace_check_applicable_P_ge_3T": full_applicable,
            "full_trace_not_identical_to_alone": bad_full if full_applicable else None}


def workload(spec, res, lay):
    """Per-tick synaptic words and rows per post core, split by what caused them."""
    pops = {p.name: p for p in spec.populations}
    in_window = np.zeros(spec.run_ticks, dtype=bool)
    for b in range(lay.B):
        in_window[lay.window_ticks(b)] = True
    hid_spk = res.spikes["hidden"]
    inp = np.zeros((spec.run_ticks, spec.sources[0].n), dtype=bool)
    for j, ts in enumerate(spec.sources[0].spike_ticks):
        inp[ts, j] = True
    cats = {"input": inp, "hidden_window": hid_spk & in_window[:, None],
            "hidden_residual": hid_spk & ~in_window[:, None]}
    out = {}
    for post in ("hidden", "output"):
        cores = sr._cores(pops[post])
        nc = int(cores.max()) + 1
        per = {}
        for pr in spec.projections:
            if pr.post != post:
                continue
            rl = np.zeros((spec.size(pr.pre), nc), dtype=np.int64)
            np.add.at(rl, (pr.conns[:, 0].astype(int), cores[pr.conns[:, 1].astype(int)]), 1)
            for cname, spk in cats.items():
                if (cname == "input") != (pr.pre == "input"):
                    continue
                w = spk.astype(np.int64) @ rl
                r = spk.astype(np.int64) @ (rl > 0)
                k = f"{pr.label}<-{cname}"
                per[k] = {"words_total": int(w.sum()), "words_max_per_tick_per_core": int(w.max()),
                          "rows_total": int(r.sum()), "rows_max_per_tick_per_core": int(r.max())}
        out[post] = {"cores": nc, "by_source": per,
                     "words_max_per_tick_per_core_all": int(res.words[post].max()),
                     "words_mean_per_tick_per_core_all": float(res.words[post].mean()),
                     "rows_max_per_tick_per_core_all": int(res.rows[post].max()),
                     "words_total": int(res.words[post].sum()), "rows_total": int(res.rows[post].sum())}
    out["packets_max_per_tick"] = {k: int(v.max()) for k, v in res.packets.items()}
    out["packets_total"] = {k: int(v.sum()) for k, v in res.packets.items()}
    out["run_ticks"] = spec.run_ticks
    return out


def tightness_witness(Tw):
    """1 input -> 1 hidden -> 1 output; weight 10*theta, input only at the last step.
    The hidden unit spikes on every residual tick up to start + 2T - 1, whose
    inhibition (delays up to T - 1) reaches start + 3T - 2."""
    theta = 1.0
    w1 = np.array([[10.0, 0.6]])     # input 0 drives sample 0; input 1 (0.6 theta) drives sample 1
    w2 = np.array([[1.0]])
    a = np.zeros((Tw, 2, 2))
    a[Tw - 1, 0, 0] = 1.0            # sample 0: strong input only at its last step -> residual spikes
    a[0, 1, 1] = 1.0                 # sample 1: V = 1.1 theta at its first tick; one stale inhibition
    #                                  (-theta) would suppress that spike -> detectable contamination
    res = {}
    for P in range(max(1, 2 * Tw - 1), 3 * Tw + 2):
        _, lay, r, ro = stream(w1, theta, w2, a, P)
        ref_out, ref_spk, _ = isolated(w1, theta, w2, a)
        res[P] = {"window_spike_mismatches": int((ro["window_spikes"] != ref_spk).sum()),
                  "readout_mismatches": int((np.abs(ro["y"] - ref_out) > 0).any(axis=1).sum())}
    clean = {P: v["window_spike_mismatches"] == 0 and v["readout_mismatches"] == 0 for P, v in res.items()}
    first_clean = min(P for P in res if all(clean[q] for q in res if q >= P))
    return {"T": Tw, "by_period": res, "smallest_clean_period": first_clean, "bound_3T_minus_2": 3 * Tw - 2}


def random_networks(rng, n_trials=60):
    """Random sizes, large signed weights and dense random binary trains, P = 3T - 2."""
    fails = []
    for k in range(n_trials):
        Tk = int(rng.choice([1, 2, 3, 4, 6, 8]))
        n_in, n_hid, n_out, B = (int(v) for v in rng.integers([3, 2, 2, 3], [20, 12, 6, 9]))
        theta = float(rng.uniform(0.5, 4.0))
        w1 = rng.normal(0, 1.5 * theta, (n_hid, n_in))
        w2 = rng.normal(0, 1.0, (n_out, n_hid))
        a = (rng.random((Tk, B, n_in)) < rng.uniform(0.2, 0.9)).astype(float)
        P = 3 * Tk - 2
        _, lay, r, ro = stream(w1, theta, w2, a, P)
        c = compare_to_isolated(w1, theta, w2, a, ro)
        iso = isolation_check(w1, theta, w2, a, r, lay, range(B))
        if c["window_spike_mismatches"] or c["readout_mismatches"] or iso["intended_not_identical_to_alone"]:
            fails.append({"trial": k, "T": Tk, **c, **iso})
    return {"trials": n_trials, "period": "3T-2", "failures": fails}


def adversarial_frozen(w1, theta, w2, rng):
    n_in = w1.shape[1]
    seqs = {}
    full = np.ones((T, 4, n_in))
    seqs["all_pixels_every_step"] = full
    last = np.zeros((T, 4, n_in))
    last[T - 1] = 1.0
    seqs["all_pixels_last_step_only"] = last
    alt = np.zeros((T, 6, n_in))
    alt[:, ::2] = 1.0
    seqs["alternating_all_on_all_off"] = alt
    seqs["random_binary_density_0.5"] = (rng.random((T, 40, n_in)) < 0.5).astype(float)
    pos = np.clip(w1, 0, None)
    top = np.argsort(-pos.sum(axis=0))[:200]
    burst = np.zeros((T, 6, n_in))
    burst[:, :, top] = 1.0
    seqs["200_most_excitatory_pixels_every_step"] = burst
    out = {}
    for name, a in seqs.items():
        out[name] = {}
        for P in (sr.min_safe_period(T), P_PLANNED):
            _, lay, r, ro = stream(w1, theta, w2, a, P)
            c = compare_to_isolated(w1, theta, w2, a, ro)
            c.update(isolation_check(w1, theta, w2, a, r, lay, range(a.shape[1])))
            c["stream_saturated_slots"] = r.saturated_slots
            c["residual_hidden_spikes"] = ro["residual_hidden_spikes"]
            c["output_spikes"] = ro["output_spikes"]
            out[name][f"P={P}"] = c
    return out


def main(npz, out_json):
    t0 = time.time()
    d = np.load(npz)
    rng = np.random.default_rng(20261213)
    report = {"T": T, "P_planned": P_PLANNED, "min_safe_period_bound": sr.min_safe_period(T),
              "timing_convention": {"input_tick_of_step_t": "start + t",
                                    "hidden_evaluation_tick_of_step_tau": "start + tau + 1",
                                    "output_gsyn_readout_tick": "start + T + 1",
                                    "output_v_readout_tick": "start + T + 2", "start_of_sample_b": "1 + b*P"},
              "seeds": {}}
    x_all, y_all = d["x_val"], d["y_val"]
    pos = d["nc02b_positions"]
    for seed in range(3):
        w1, theta, w2 = d[f"w1_s{seed}"], float(d[f"theta_s{seed}"]), d[f"w2_s{seed}"]
        rs = {}
        a = trains_of(x_all[pos])
        spec, lay, res, ro = stream(w1, theta, w2, a, P_PLANNED, hidden_per_core=10)
        rs["nc02b_100"] = {**compare_to_isolated(w1, theta, w2, a, ro),
                           **isolation_check(w1, theta, w2, a, res, lay, range(lay.B)),
                           "stream_saturated_slots": res.saturated_slots,
                           "window_hidden_spikes": ro["window_hidden_spikes"],
                           "residual_hidden_spikes": ro["residual_hidden_spikes"],
                           "residual_profile": residual_profile(res, lay),
                           "v_equals_gsyn_next_tick": bool(np.array_equal(ro["v_out_raw"], ro["gsyn_out_raw"])),
                           "run_ticks": spec.run_ticks, "workload_hidden_per_core_10": workload(spec, res, lay)}
        sweep = {}
        for P in range(T, P_PLANNED + 1):
            _, l2, r2, ro2 = stream(w1, theta, w2, a, P)
            c = compare_to_isolated(w1, theta, w2, a, ro2)
            sweep[P] = {**c, "saturated_slots": sum(v for k, v in r2.saturated_slots.items() if "skipped" not in k)}
        rs["spacing_sweep_nc02b_100"] = sweep
        rs["adversarial_frozen_weights"] = adversarial_frozen(w1, theta, w2, rng)
        # all 5,000 validation images, P = 16
        a5 = trains_of(x_all)
        spec5, lay5, res5, ro5 = stream(w1, theta, w2, a5, P_PLANNED, hidden_per_core=10)
        c7_out, c7_spk = sm.c7_float(w1, theta, w2, a5)
        iso = compare_to_isolated(w1, theta, w2, a5, ro5)
        rs["validation_5000"] = {
            **iso,
            "hidden_spike_differences_vs_float_c7": int((ro5["window_spikes"] != c7_spk).sum()),
            "hidden_spike_positions": int(c7_spk.size),
            "prediction_agreement_with_c7_pct": float((ro5["pred"] == c7_out.argmax(1)).mean() * 100),
            "accuracy_fixed_point_pct": float((ro5["pred"] == y_all).mean() * 100),
            "accuracy_c7_pct": float((c7_out.argmax(1) == y_all).mean() * 100),
            "window_hidden_spikes": ro5["window_hidden_spikes"],
            "residual_hidden_spikes": ro5["residual_hidden_spikes"],
            "residual_profile": residual_profile(res5, lay5),
            "stream_saturated_slots": res5.saturated_slots,
            "workload_hidden_per_core_10": workload(spec5, res5, lay5)}
        report["seeds"][str(seed)] = rs
        print(f"seed {seed} done {time.time() - t0:.0f}s", flush=True)
    report["tightness_witness"] = {str(Tw): tightness_witness(Tw) for Tw in (1, 2, 3, 4, 6, 8)}
    report["random_synthetic_networks"] = random_networks(rng)
    tot = sum(report["seeds"][s]["validation_5000"]["hidden_spike_differences_vs_float_c7"] for s in "012")
    report["r1_total_hidden_spike_differences_vs_c7_3_seeds"] = tot
    report["runtime_s"] = time.time() - t0
    with open(out_json, "x") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "seeds"}, indent=1)[:4000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
