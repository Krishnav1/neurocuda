"""Export hash-verified frozen weights and C7 validation images to a numpy-only .npz.

Lets simulators without torch (the NEST environment) use exactly the same data.
Also fixes the predetermined NC-02B image set: every 50th position of the sorted
C7 validation index list (100 images), chosen by rule before any hardware result.

Usage: python export_inputs.py RUN_DIR TRAIN_DATA_DIR OUT_NPZ
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

import common


def main(run_dir, data_dir, out):
    if Path(out).exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    xv, yv, idx = common.load_validation(data_dir)
    sel = np.arange(0, len(yv), 50)
    arrays = {"x_val": xv, "y_val": yv, "val_index": idx, "nc02b_positions": sel,
              "nc02b_mnist_train_index": idx[sel]}
    for s in (0, 1, 2):
        w1, theta, w2 = common.load_frozen(run_dir, s)
        arrays[f"w1_s{s}"], arrays[f"theta_s{s}"], arrays[f"w2_s{s}"] = w1, np.float64(theta), w2
    np.savez(out, **arrays)
    h = hashlib.sha256(np.ascontiguousarray(idx[sel]).astype(np.int64).tobytes()).hexdigest()
    print(f"wrote {out}; NC-02B set = 100 images, MNIST-train indices sha256 {h}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
