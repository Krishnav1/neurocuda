"""NC-02A NEST checks: synthetic tests first, then the frozen C7 MLP on validation images.

Usage: python nest_checks.py INPUTS_NPZ OUT_JSON [N_VAL]
Runs in an environment with nest-simulator 3.10 and numpy (no torch needed).
"""
import json
import sys
import time

import numpy as np

import semantics as sm
from nest_prototype import unrolled_run, hard_reset_run

T = 4


def rate(x, T):
    return np.stack([np.floor((t + 1) * x + 0.5) - np.floor(t * x + 0.5) for t in range(T)])


def cmp(out, sp, ref_out, ref_sp):
    return {"hidden_spike_mismatches": int((sp != ref_sp).sum()), "hidden_spike_elements": int(ref_sp.size),
            "hidden_spikes_reference": int(ref_sp.sum()),
            "max_abs_output_diff": float(np.abs(out - ref_out).max()),
            "prediction_agreement_pct": float((out.argmax(1) == ref_out.argmax(1)).mean() * 100)}


def main(npz, out_json, n_val=1000):
    t0 = time.time()
    d = np.load(npz)
    res = {"T": T, "simulator": "NEST " + __import__("nest").__version__, "checks": {}}
    rng = np.random.default_rng(20261213)

    # 1. one IF neuron, three signed inputs, deterministic spike trains, several T
    for Tn in (1, 4, 8):
        w1, w2, theta = np.array([[0.7, -0.4, 0.55]]), np.array([[1.0]]), 1.0
        a = (rng.random((Tn, 300, 3)) < 0.5).astype(float)
        ro, rs = sm.c7_float(w1, theta, w2, a)
        no, ns = unrolled_run(w1, theta, w2, a)
        res["checks"][f"single_neuron_unrolled_T{Tn}"] = cmp(no, ns, ro, rs)

    # 2. small signed network 20-8-3, rate-coded inputs, T=4
    w1, w2, theta = rng.normal(0, 0.5, (8, 20)), rng.normal(0, 0.5, (3, 8)), 1.3
    a = rate(rng.random((400, 20)), T)
    ro, rs = sm.c7_float(w1, theta, w2, a)
    res["checks"]["small_net_unrolled"] = cmp(*unrolled_run(w1, theta, w2, a), ro, rs)
    bo, bs = sm.hard_reset_float(w1, theta, w2, a, v_reset=0.0, floor=True)
    res["checks"]["small_net_hard_reset_vs_B1_model"] = cmp(*hard_reset_run(w1, theta, w2, a), bo, bs)

    # 3. frozen C7 MLP on validation images (NC-02B set + first n_val)
    x, y = d["x_val"], d["y_val"]
    sets = {"nc02b_100": d["nc02b_positions"], f"first_{n_val}": np.arange(n_val)}
    for s in (0, 1, 2):
        w1, theta, w2 = d[f"w1_s{s}"], float(d[f"theta_s{s}"]), d[f"w2_s{s}"]
        for name, pos in sets.items():
            a = rate(x[pos], T)
            ro, rs = sm.c7_float(w1, theta, w2, a)
            t1 = time.time()
            no, ns = unrolled_run(w1, theta, w2, a)
            r = cmp(no, ns, ro, rs)
            r.update({"accuracy_nest_pct": float((no.argmax(1) == y[pos]).mean() * 100),
                      "accuracy_reference_pct": float((ro.argmax(1) == y[pos]).mean() * 100),
                      "runtime_s": time.time() - t1})
            res["checks"][f"frozen_seed{s}_{name}_unrolled"] = r
            if name == "nc02b_100":
                bo, bs = sm.hard_reset_float(w1, theta, w2, a, v_reset=0.0, floor=True)
                ho, hs = hard_reset_run(w1, theta, w2, a)
                r = cmp(ho, hs, bo, bs)
                r["vs_C7_reference"] = cmp(ho, hs, ro, rs)
                r["accuracy_nest_pct"] = float((ho.argmax(1) == y[pos]).mean() * 100)
                res["checks"][f"frozen_seed{s}_{name}_hard_reset_B1"] = r
    res["runtime_s"] = time.time() - t0
    for k, v in res["checks"].items():
        print(f"{k:<44} mism {v['hidden_spike_mismatches']:>6}/{v['hidden_spike_elements']:<8} "
              f"maxdiff {v['max_abs_output_diff']:.3g}  agree {v['prediction_agreement_pct']:.2f}"
              + (f"  acc nest {v['accuracy_nest_pct']:.2f}" if "accuracy_nest_pct" in v else ""))
    with open(out_json, "x") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000)
