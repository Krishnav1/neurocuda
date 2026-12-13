"""NC-02A: quantify each SpiNNaker deployment option on the C7 *validation* split.

Inputs: frozen C7 checkpoints (hash-verified) and MNIST training files only.
Ring-buffer ranges ("calibrated") come from 10,000 training-split images, never
from the validation images they are evaluated on. No test data is opened.

Usage: python run_emulation.py RUN_DIR TRAIN_DATA_DIR OUT_JSON
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import common
import semantics as sm
from neurocuda.reference import simulate_if_network
from neurocuda.evaluation import split_indices

T = 4  # frozen T* from C7 (validation-selected); not changed here


def calibration_bounds(w1, theta, w2, a, unrolled, margin=1.25):
    """Largest per-tick receptor totals seen on calibration images (float), times margin."""
    p1, n1 = sm.split_signed(w1)
    p2, n2 = sm.split_signed(theta * w2)
    _, s = sm.c7_float(w1, theta, w2, a)
    he = hi = oe = oi = 0.0
    cum = np.zeros(a.shape[1:])
    n = np.zeros((a.shape[1], w1.shape[0]))
    for t in range(a.shape[0]):
        cum += a[t]
        x = cum if unrolled else a[t]
        he = max(he, (x @ p1.T).max())
        hi = max(hi, (x @ n1.T + (theta * n if unrolled else 0)).max())
        n += s[t]
        if not unrolled:
            oe = max(oe, (s[t] @ p2.T).max())
            oi = max(oi, (s[t] @ n2.T).max())
    if unrolled:
        c = s.sum(axis=0)
        oe, oi = (c @ p2.T).max(), (c @ n2.T).max()
    return sm.Bounds(he * margin, hi * margin, oe * margin, oi * margin)


def compare(name, out, spikes, ref_out, ref_spikes, y, extra=None):
    pred, ref_pred = out.argmax(1), ref_out.argmax(1)
    r = {
        "variant": name,
        "accuracy_pct": float((pred == y).mean() * 100),
        "prediction_agreement_pct": float((pred == ref_pred).mean() * 100),
        "n_disagreements": int((pred != ref_pred).sum()),
        "hidden_spike_mismatches": int((spikes != ref_spikes).sum()),
        "hidden_spike_elements": int(ref_spikes.size),
        "samples_with_any_spike_mismatch": int((spikes != ref_spikes).any(axis=(0, 2)).sum()),
        "max_abs_output_diff": float(np.abs(out - ref_out).max()),
    }
    if extra:
        r.update(extra)
    return r


def main(run_dir, data_dir, out_json):
    t0 = time.time()
    xv, yv, _ = common.load_validation(data_dir)
    av = common.rate_trains(xv, T)
    raw = common.c7.load_mnist(data_dir, "train")
    tr_idx, _ = split_indices(len(raw), common.c7.PROTOCOL["n_val"], common.c7.PROTOCOL["split_seed"])
    xc = raw.data.double().div(255.0).view(len(raw), -1).numpy()[tr_idx[:10000]]
    ac = common.rate_trains(xc, T)
    recorded = json.loads((__import__("pathlib").Path(run_dir) / "run.json").read_text())
    rec_vals = recorded["aggregate_validation"]["snn_val"]["rate"][str(T)]["values"]

    results = {"T": T, "n_validation": int(len(yv)), "calibration": "10,000 training-split images, margin 1.25",
               "assumptions": sm.ASSUMPTIONS, "seeds": {}}
    for seed in (0, 1, 2):
        w1, theta, w2 = common.load_frozen(run_dir, seed)
        ref_out, ref_sp = sm.c7_float(w1, theta, w2, av)
        indep = simulate_if_network([w1, w2], [theta], xv, T, encoding="rate")
        gate = {
            "c7_val_accuracy_recorded": rec_vals[seed],
            "c7_val_accuracy_recomputed": float((ref_out.argmax(1) == yv).mean() * 100),
            "independent_reference_spike_mismatches": int((np.stack(indep["spikes"][0]) != ref_sp).sum()),
            "independent_reference_max_output_diff": float(np.abs(indep["output"] - ref_out).max()),
        }
        rows = []
        for label, unrolled, fn in (("A1_unrolled_builtin", True, sm.unrolled_exact),
                                    ("A2_custom_soft_reset", False, sm.native_soft_reset),
                                    ("B1_IF_trunc_delta_hard_reset", False, sm.trunc_hard_reset)):
            for bname, b in (("worst_case", sm.worst_case_bounds(w1, theta, w2, T, unrolled)),
                             ("calibrated", calibration_bounds(w1, theta, w2, ac, unrolled))):
                try:
                    out, sp, sats, sh = fn(w1, theta, w2, av, b)
                except OverflowError as e:
                    rows.append({"variant": f"{label}/{bname}", "error": str(e)})
                    continue
                lsb = {k: 2.0 ** (v - 15) for k, v in sh.items()}
                rows.append(compare(f"{label}/{bname}", out, sp, ref_out, ref_sp, yv,
                                    {"shifts": sh, "weight_lsb": lsb, "saturations": sats}))
                hc = sm.host_readout(w2, theta, sp)
                rows.append(compare(f"C_hybrid[{label}/{bname}]+host_readout", hc, sp, ref_out, ref_sp, yv))
        for vname, kw in (("B1_float_hard_reset_trunc_vreset0", dict(v_reset=0.0, floor=True)),
                          ("B2_float_hard_reset_no_floor_leak1e-3", dict(v_reset=0.0, floor=False, leak=1e-3)),
                          ("B_float_hard_reset_no_floor_no_leak", dict(v_reset=0.0, floor=False))):
            out, sp = sm.hard_reset_float(w1, theta, w2, av, **kw)
            rows.append(compare(vname, out, sp, ref_out, ref_sp, yv))
        results["seeds"][seed] = {"theta": theta, "reference_gate": gate, "variants": rows}
        print(f"seed {seed}: recorded {rec_vals[seed]} recomputed {gate['c7_val_accuracy_recomputed']:.2f} "
              f"indep mismatches {gate['independent_reference_spike_mismatches']}", flush=True)
        for r in rows:
            if "error" in r:
                print(f"  {r['variant']:<62} ERROR {r['error']}")
            else:
                print(f"  {r['variant']:<62} acc {r['accuracy_pct']:6.2f}  agree {r['prediction_agreement_pct']:6.2f}"
                      f"  spk-mis {r['hidden_spike_mismatches']:>6}  sat {r.get('saturations', '')}")
    results["runtime_s"] = time.time() - t0
    with open(out_json, "x") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
