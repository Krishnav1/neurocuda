"""NC-02A R4: arithmetic verification of the quantised A1 deployment (numpy only).

For each frozen seed: S16.15 rounding of the threshold and V_rest, the
inhibitory self-weight on its receptor grid, worst-case ring-buffer totals
computed from the *individually rounded* 16-bit words, weights that round to
zero, the output threshold margin and the values the chip derives at start-up.

Usage: python arithmetic_checks.py INPUTS_NPZ OUT_JSON
"""
from __future__ import annotations

import json
import sys

import numpy as np

import semantics as sm
import stream_reference as sr

T = 4


def seed_checks(w1, theta, w2):
    spec, _ = sr.a1_spec(w1, theta, w2, np.zeros((T, 1, w1.shape[1])))
    hid_sh, out_sh = spec.shifts("hidden"), spec.shifts("output")
    enc_h = sr.encoded_cell(spec.pop("hidden").cell)
    enc_o = sr.encoded_cell(spec.pop("output").cell)
    thr, vr = enc_h["v_thresh"], enc_h["v_rest"]
    q_self = int(sr.weight_words([theta], hid_sh[1])[0])
    self_raw = q_self << hid_sh[1]
    p1, n1 = sr.split_signed(w1)
    p2, n2 = sr.split_signed(theta * w2)
    words = {"hid_exc": sr.weight_words(p1, hid_sh[0]), "hid_inh": sr.weight_words(n1, hid_sh[1]),
             "out_exc": sr.weight_words(p2, out_sh[0]), "out_inh": sr.weight_words(n2, out_sh[1])}
    floats = {"hid_exc": p1, "hid_inh": n1, "out_exc": p2, "out_inh": n2}
    shifts = {"hid_exc": hid_sh[0], "hid_inh": hid_sh[1], "out_exc": out_sh[0], "out_inh": out_sh[1]}
    bounds = {}
    for k, q in words.items():
        per_post = T * q.sum(axis=1)
        if k == "hid_inh":
            per_post = per_post + (T - 1) * q_self
        worst = int(per_post.max())
        f = floats[k]
        bounds[k] = {"shift": shifts[k], "weight_lsb": 2.0 ** (shifts[k] - 15),
                     "worst_case_slot_total_words": worst, "slot_capacity_words": sr.U16,
                     "headroom_words": sr.U16 - worst, "saturation_possible": worst > sr.U16,
                     "nonzero_weights": int((f > 0).sum()),
                     "nonzero_weights_rounded_to_zero": int(((f > 0) & (q == 0)).sum()),
                     "max_abs_weight_error": float(np.abs(q * 2.0 ** (shifts[k] - 15) - f).max()),
                     "max_word": int(q.max())}
    out_max_raw = enc_o["v_rest"] + (min(bounds["out_exc"]["worst_case_slot_total_words"], sr.U16) << out_sh[0])
    hid_min_raw = vr - (sr.U16 << hid_sh[1])
    hid_max_raw = vr + (sr.U16 << hid_sh[0])
    return {
        "theta_float": theta,
        "theta_raw": thr, "theta_rounding_error": thr * sr.LSB - theta,
        "v_rest_raw": vr, "v_rest_rounding_error": vr * sr.LSB - theta / 2,
        "semantics_s1615_matches_toolchain_rule": bool(sm.s1615_units(theta) == thr
                                                       and sm.s1615_units(theta / 2) == vr),
        "self_inhibition": {"receptor_shift": hid_sh[1], "word": q_self, "raw": self_raw,
                            "value": self_raw * sr.LSB, "minus_threshold_raw": self_raw - thr,
                            "minus_threshold": (self_raw - thr) * sr.LSB,
                            "note": "soft reset subtracts the self-inhibition value, "
                                    "the threshold test uses theta_raw; "
                                    "after k spikes the reconstructed membrane differs from an ideal soft reset by "
                                    "k*(theta_raw - self_raw) raw units. The matched reference includes this."},
        "receptors": bounds,
        "output_v_max_reachable_raw": out_max_raw, "output_v_thresh_raw": enc_o["v_thresh"],
        "output_can_spike": out_max_raw >= enc_o["v_thresh"],
        "hidden_alpha_range_raw": [hid_min_raw, hid_max_raw],
        "s1615_overflow_possible": hid_min_raw < sr.INT32_MIN or hid_max_raw > sr.INT32_MAX
        or out_max_raw > sr.INT32_MAX,
        "derived_on_chip": {"hidden": {k: enc_h[k] for k in ("R", "exp_TC", "T_refract", "scale_factor")},
                            "output": {k: enc_o[k] for k in ("R", "exp_TC", "T_refract", "scale_factor")}},
    }


def main(npz, out_json):
    d = np.load(npz)
    rep = {"T": T, "seeds": {}}
    for s in range(3):
        rep["seeds"][str(s)] = seed_checks(d[f"w1_s{s}"], float(d[f"theta_s{s}"]), d[f"w2_s{s}"])
    rep["all_safe"] = all(not v["output_can_spike"] and not v["s1615_overflow_possible"]
                          and not any(b["saturation_possible"] for b in v["receptors"].values())
                          for v in rep["seeds"].values())
    with open(out_json, "x") as fh:
        json.dump(rep, fh, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
