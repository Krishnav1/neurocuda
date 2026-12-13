"""Matched software reference for the proposed NC-02B run (Option A1, worst-case ring-buffer ranges).

For the 100 predetermined validation images and each frozen seed, writes the
bit-level expected hidden spikes (T, 100, 100), the expected output membrane
values and predictions from the sPyNNaker-arithmetic emulator, next to the
original float64 C7 values. numpy only.

Usage: python make_matched_reference.py INPUTS_NPZ OUT_NPZ OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np

import semantics as sm

T = 4


def main(npz, out_npz, out_json):
    for p in (out_npz, out_json):
        if Path(p).exists():
            raise SystemExit(f"{p} exists; refusing to overwrite")
    d = np.load(npz)
    pos = d["nc02b_positions"]
    x, y = d["x_val"][pos], d["y_val"][pos]
    a = np.stack([np.floor((t + 1) * x + 0.5) - np.floor(t * x + 0.5) for t in range(T)])
    arrays = {"positions": pos, "mnist_train_index": d["nc02b_mnist_train_index"], "labels": y,
              "input_spikes": a.astype(np.uint8)}
    summary = {"T": T, "n": int(len(y)), "variant": "A1 unrolled built-in, worst-case max_expected_summed_weight",
               "assumptions": sm.ASSUMPTIONS, "seeds": {}}
    for s in (0, 1, 2):
        w1, theta, w2 = d[f"w1_s{s}"], float(d[f"theta_s{s}"]), d[f"w2_s{s}"]
        ref_out, ref_sp = sm.c7_float(w1, theta, w2, a)
        b = sm.worst_case_bounds(w1, theta, w2, T, unrolled=True)
        out, sp, sats, sh = sm.unrolled_exact(w1, theta, w2, a, b)
        arrays.update({f"s{s}_matched_hidden_spikes": sp, f"s{s}_matched_output": out,
                       f"s{s}_matched_pred": out.argmax(1), f"s{s}_c7_hidden_spikes": ref_sp,
                       f"s{s}_c7_output": ref_out, f"s{s}_c7_pred": ref_out.argmax(1)})
        summary["seeds"][s] = {
            "max_expected_summed_weight": vars(b), "shifts": sh, "saturations": sats,
            "matched_accuracy_pct": float((out.argmax(1) == y).mean() * 100),
            "c7_accuracy_pct": float((ref_out.argmax(1) == y).mean() * 100),
            "matched_vs_c7_prediction_agreement_pct": float((out.argmax(1) == ref_out.argmax(1)).mean() * 100),
            "matched_vs_c7_hidden_spike_mismatches": int((sp != ref_sp).sum()),
            "hidden_spike_elements": int(sp.size), "matched_hidden_spikes": int(sp.sum()),
        }
    np.savez_compressed(out_npz, **arrays)
    with open(out_json, "x") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary["seeds"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
