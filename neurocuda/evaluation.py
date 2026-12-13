"""
Evaluation hygiene: data partitions, dataset identity, seeds, provenance, accuracy.

Rules this module supports (NC-01C+D, C6):
  * training data trains; validation data selects (checkpoints, hyperparameters,
    timesteps); test data is evaluated once, at the end, and never selects;
  * partitions are reproducible from a recorded seed and verified disjoint;
  * every result carries the dataset fingerprint, split hashes, seed and the
    software/git state that produced it.
"""
from __future__ import annotations

import hashlib
import os
import platform
import random
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from .temporal import run_snn


# ---------------------------------------------------------------- seeds
def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch; optionally request deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------- partitions
def index_hash(indices: Sequence[int]) -> str:
    """SHA-256 of the index list (as little-endian int64)."""
    arr = np.asarray(list(indices), dtype="<i8")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def split_indices(n: int, n_val: int, seed: int) -> Tuple[list, list]:
    """Reproducible random partition of range(n) into (train, val) index lists.

    The permutation comes from torch.randperm with a dedicated generator seeded
    with ``seed``; both lists are returned sorted.
    """
    if not 0 < n_val < n:
        raise ValueError(f"need 0 < n_val < n, got n_val={n_val}, n={n}")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    val = sorted(perm[:n_val])
    train = sorted(perm[n_val:])
    assert_disjoint(train, val)
    return train, val


def assert_disjoint(*index_sets: Iterable[int]) -> None:
    """Raise ValueError if any two index sets share an element."""
    seen: Dict[int, int] = {}
    for k, s in enumerate(index_sets):
        s = list(s)
        if len(set(s)) != len(s):
            raise ValueError(f"index set {k} contains duplicates")
        for i in s:
            if i in seen:
                raise ValueError(f"index {i} is in both set {seen[i]} and set {k}")
            seen[i] = k


def train_val_split(dataset: Dataset, n_val: int, seed: int):
    """Split ``dataset`` into (train Subset, val Subset, info dict)."""
    train_idx, val_idx = split_indices(len(dataset), n_val, seed)
    info = {
        "split_seed": seed,
        "n_total": len(dataset),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "train_index_sha256": index_hash(train_idx),
        "val_index_sha256": index_hash(val_idx),
    }
    return Subset(dataset, train_idx), Subset(dataset, val_idx), info


# ---------------------------------------------------------------- dataset identity
def _tensor_bytes(x) -> bytes:
    if torch.is_tensor(x):
        return x.detach().cpu().contiguous().numpy().tobytes()
    return np.ascontiguousarray(np.asarray(x)).tobytes()


def dataset_fingerprint(dataset: Dataset) -> Dict:
    """SHA-256 identity of a dataset's raw content.

    Datasets exposing ``.data`` and ``.targets`` (torchvision MNIST/CIFAR) are
    hashed from those arrays (raw, before transforms). Otherwise every sample
    (input, label) is hashed in order.
    """
    h = hashlib.sha256()
    if hasattr(dataset, "data") and hasattr(dataset, "targets"):
        h.update(_tensor_bytes(dataset.data))
        h.update(_tensor_bytes(dataset.targets))
        method = "data+targets"
    else:
        for i in range(len(dataset)):
            x, y = dataset[i]
            h.update(_tensor_bytes(x))
            h.update(_tensor_bytes(y))
        method = "samples"
    return {"sha256": h.hexdigest(), "n": len(dataset), "method": method}


# ---------------------------------------------------------------- accuracy
def evaluate(model: torch.nn.Module, loader, T: Optional[int] = None, encoding: str = "analog",
             input_mode: str = "static", device=None) -> Dict:
    """Classification accuracy with explicit timestep semantics (run_snn).

    Returns {"accuracy": %, "correct": int, "total": int}. The model is put in
    eval mode; neuron state is reset for every batch.
    """
    device = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    correct = total = 0
    for data, labels in loader:
        out = run_snn(model, data.to(device), T, encoding=encoding, input_mode=input_mode).output
        correct += (out.argmax(1).cpu() == labels.cpu()).sum().item()
        total += labels.size(0)
    return {"accuracy": 100.0 * correct / max(total, 1), "correct": correct, "total": total}


# ---------------------------------------------------------------- provenance
def _git(args, cwd):
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
    except Exception:
        return None


def provenance(extra: Optional[Dict] = None) -> Dict:
    """Software, hardware and git state for a result record."""
    import neurocuda
    repo = Path(neurocuda.__file__).resolve().parents[1]
    sha = _git(["rev-parse", "HEAD"], repo)
    dirty = _git(["status", "--porcelain", "--untracked-files=no"], repo)
    try:
        import snntorch
        snn_v = snntorch.__version__
    except Exception:
        snn_v = None
    rec = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": sha,
        "git_dirty": None if dirty is None else bool(dirty),
        "neurocuda": neurocuda.__version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "snntorch": snn_v,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    if extra:
        rec.update(extra)
    return rec
