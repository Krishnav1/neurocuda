"""NC-02A shared helpers: frozen C7 checkpoints and the C7 *validation* split.

Read-only with respect to the frozen C7 run: every checkpoint is verified
against the SHA-256 recorded in run.json before use. Only the MNIST *training*
files are opened (the C7 split carves the 5,000 validation images out of them);
the test files are never touched.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "experiments"))

import mnist_mlp_convert as c7  # noqa: E402  (frozen C7 script at the approved commit)
from neurocuda.evaluation import split_indices, index_hash  # noqa: E402

C7_RUN_JSON_SHA256 = "615cd635290be34083bcb4f3724da9cc6c5ca96c18308e5bd18162413df9d246"
C7_VAL_INDEX_SHA256 = "e1f4a1de3b6a574559c71f58127c0e23a9a9e561a4af7313a16d3af3810e80a8"


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(run_dir, seed):
    """Return (W1 (100,784), theta, W2 (10,100)) as float64 for one frozen seed, hash-verified."""
    run_dir = Path(run_dir)
    if sha256(run_dir / "run.json") != C7_RUN_JSON_SHA256:
        raise RuntimeError("run.json does not match the frozen C7 run")
    run = json.loads((run_dir / "run.json").read_text())
    ck = run["checkpoints"][str(seed)]["snn"]
    path = run_dir / ck["file"]
    if sha256(path) != ck["sha256"]:
        raise RuntimeError(f"{path.name} does not match its recorded SHA-256")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    w1 = sd["0.weight"].double().numpy()
    theta = float(sd["1.thresh"].double())
    w2 = sd["2.weight"].double().numpy()
    return w1, theta, w2


def load_validation(data_dir, n=None):
    """C7 validation split (split seed 0, 5,000 images) from the training files only."""
    raw = c7.load_mnist(data_dir, "train")
    _, val_idx = split_indices(len(raw), c7.PROTOCOL["n_val"], c7.PROTOCOL["split_seed"])
    if index_hash(val_idx) != C7_VAL_INDEX_SHA256:
        raise RuntimeError("validation indices differ from the C7 split")
    x = raw.data.double().div(255.0).view(len(raw), -1).numpy()[val_idx]
    y = raw.targets.numpy()[val_idx]
    if n is not None:
        x, y = x[:n], y[:n]
    return x, y, np.asarray(val_idx[: len(y)])


def rate_trains(x, T):
    """Deterministic C7 rate code: (T, B, 784) array of 0/1 spikes."""
    return np.stack([np.floor((t + 1) * x + 0.5) - np.floor(t * x + 0.5) for t in range(T)])
