"""
C7 — MNIST 784-100-10 bias-free MLP: ANN training, ANN->SNN conversion,
validation-based timestep selection, and a gated one-time test evaluation.
Protocol: docs/C7_MNIST_PROTOCOL.md.

Two phases (CPU only):

1. develop — training and validation only. Writes a NEW run directory with
   run.json, the frozen per-seed ANN/SNN checkpoints and their SHA-256. The
   MNIST test files are never opened (the loader refuses them).

       python scripts/experiments/mnist_mlp_convert.py develop --data-dir DIR --out-dir RUN

2. evaluate-test — the single official test evaluation of the frozen
   checkpoints of a develop run. Every gate below must pass before the test
   files can be opened; the attempt is recorded durably either way.

       python scripts/experiments/mnist_mlp_convert.py evaluate-test --run-dir RUN \
           --data-dir DIR --out-dir NEW --protocol-sha256 <sha> --approved-commit <commit>

   Gates: protocol document hash; HEAD == approved commit == develop commit;
   clean working tree (now and at develop time); protocol-conformant develop
   run on canonical MNIST with no overrides and the current PROTOCOL; verified
   training files and identical split; checkpoint hashes; reference gate on
   the recorded checks AND on a fresh re-run against the frozen checkpoints;
   exact reproduction of the recorded validation accuracies; recomputed T*;
   no earlier attempt on this run; a new output directory.

DIR must hold the canonical compressed IDX files (train-images-idx3-ubyte.gz,
train-labels-idx1-ubyte.gz; t10k-*.gz for evaluate-test). Each file is checked
against its pinned size, MD5 and SHA-256 before it is parsed; uncompressed
files are not accepted.

Smoke mode: develop --synthetic N (in-memory synthetic data; never evaluable).
Any hyperparameter override marks the run "protocol_conformant": false.
"""
import argparse
import copy
import gzip
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import neurocuda as nc  # noqa: E402
from neurocuda.contract import check_target_profile  # noqa: E402
from neurocuda.evaluation import (assert_disjoint, dataset_fingerprint, evaluate, provenance,  # noqa: E402
                                  set_seed, split_indices)
from neurocuda.models import IFNeuron  # noqa: E402
from neurocuda.reference import simulate_if_network  # noqa: E402
from neurocuda.temporal import run_snn  # noqa: E402

PROTOCOL_DOC = REPO / "docs" / "C7_MNIST_PROTOCOL.md"
ATTEMPT_MARKER = "OFFICIAL_TEST_ATTEMPT.json"

# ---------------------------------------------------------------- pre-registered protocol
PROTOCOL = {
    "architecture": "784-100-10 MLP, ReLU, bias=False",
    "seeds": [0, 1, 2],
    "split_seed": 0,
    "n_train": 55000,
    "n_val": 5000,
    "n_test": 10000,
    "input": "pixels / 255 in [0, 1], flattened; no normalisation",
    "ann_epochs": 20,
    "ann_lr": 1e-3,
    "ann_schedule": "constant",
    "batch_size": 128,
    "qcfs_L": 8,
    "qcfs_epochs": 5,
    "if_epochs": 5,
    "qcfs_lr": 1e-3,
    "qcfs_lambda_lr": 5e-2,
    "if_lr": 1e-3,
    "channel_wise": False,
    "T_finetune": 16,
    "encoding": "rate",
    "reference_encoding": "analog",
    "T_grid": [4, 8, 16, 32, 64],
    "T_diagnostic": [128],
    "selection_rule": "T* = smallest T in T_grid whose mean (over seeds) validation gap "
                      "ANN - SNN(rate) <= 1.0 percentage point; if none, T* = 64 and the "
                      "validation target is reported as not met",
    "targets": {"ann_mean_accuracy_min": 97.0, "gap_mean_max_pp": 1.0, "T_max": 64},
    "reference_samples": 512,
    "hidden_units": 100,
    "device": "cpu",
}
OVERRIDABLE = ["ann_epochs", "qcfs_epochs", "if_epochs", "T_finetune", "if_lr", "qcfs_L", "seeds",
               "reference_samples"]

# Reference gate tolerance for the float64 time-averaged output, |torch - NumPy|.
# With identical spikes the outputs differ only by float64 summation order
# (~1e-13 at these magnitudes); 1e-9 leaves margin without hiding a real error.
OUTPUT_TOL_FLOAT64 = 1e-9

# Canonical compressed MNIST IDX files. MD5: the published values (also used by
# torchvision). Size and SHA-256: TensorFlow Datasets url_checksums/mnist.txt.
# The magic number fixes the type (0x08 = unsigned byte) and the number of dims.
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": {"size": 9912422, "md5": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
                                   "sha256": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
                                   "magic": 0x00000803, "dims": (60000, 28, 28)},
    "train-labels-idx1-ubyte.gz": {"size": 28881, "md5": "d53e105ee54ea40749a09fcbcd1e9432",
                                   "sha256": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
                                   "magic": 0x00000801, "dims": (60000,)},
    "t10k-images-idx3-ubyte.gz": {"size": 1648877, "md5": "9fb629c4189551a2d022fa330f9573f3",
                                  "sha256": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
                                  "magic": 0x00000803, "dims": (10000, 28, 28)},
    "t10k-labels-idx1-ubyte.gz": {"size": 4542, "md5": "ec29112dd5afa0611ce80d1b7f02629c",
                                  "sha256": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
                                  "magic": 0x00000801, "dims": (10000,)},
}
SPLIT_FILES = {"train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
               "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")}


# ---------------------------------------------------------------- data
class TestSetLocked(RuntimeError):
    """Raised when the MNIST test files are requested without a passed preflight."""


class _Approval:
    """Issued only by _issue_approval() after every official-evaluation gate passed."""

    def __init__(self, key, run_dir):
        if key is not _APPROVAL_KEY:
            raise TestSetLocked("an approval can only be issued by the official preflight")
        self.run_dir = str(run_dir)


_APPROVAL_KEY = object()


def _issue_approval(run_dir):
    return _Approval(_APPROVAL_KEY, run_dir)


class RawMNIST:
    """MNIST split as uint8 images (N, 28, 28) and int64 labels, plus file hashes."""

    def __init__(self, data, targets, files):
        self.data, self.targets, self.files = data, targets, files

    def __len__(self):
        return len(self.targets)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_idx(buf, spec, name):
    """Strict IDX parser: magic, dimensions, exact length; labels must be 0..9."""
    if len(buf) < 4:
        raise ValueError(f"{name}: truncated IDX header")
    magic = int.from_bytes(buf[:4], "big")
    if magic != spec["magic"]:
        raise ValueError(f"{name}: IDX magic 0x{magic:08x}, expected 0x{spec['magic']:08x}")
    ndim = magic & 0xFF
    header = 4 + 4 * ndim
    dims = tuple(int.from_bytes(buf[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    if dims != tuple(spec["dims"]):
        raise ValueError(f"{name}: IDX dimensions {dims}, expected {tuple(spec['dims'])}")
    if len(buf) != header + math.prod(dims):
        raise ValueError(f"{name}: IDX payload is {len(buf) - header} bytes, expected {math.prod(dims)}")
    arr = np.frombuffer(buf, dtype=np.uint8, offset=header).reshape(dims)
    if ndim == 1 and int(arr.max()) > 9:
        raise ValueError(f"{name}: label value {int(arr.max())} outside 0..9")
    return arr


def read_verified_idx(path):
    """Read one canonical compressed MNIST file; verify size, MD5 and SHA-256 first."""
    path = Path(path)
    spec = MNIST_FILES.get(path.name)
    if spec is None:
        raise ValueError(f"{path.name}: not a canonical MNIST file name")
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found (only the canonical compressed .gz file is accepted)")
    raw = path.read_bytes()
    info = {"file": path.name, "size": len(raw), "md5": hashlib.md5(raw).hexdigest(),
            "sha256": hashlib.sha256(raw).hexdigest()}
    for key in ("size", "md5", "sha256"):
        if info[key] != spec[key]:
            raise ValueError(f"{path.name}: {key} {info[key]} does not match the canonical value {spec[key]}")
    buf = gzip.decompress(raw)
    arr = parse_idx(buf, spec, path.name)
    info.update({"verified": True, "decompressed_sha256": hashlib.sha256(buf).hexdigest(),
                 "dims": list(arr.shape)})
    return arr, info


def load_mnist(data_dir, split, approval=None):
    """Load a verified MNIST split. The test split needs an approval from the official preflight."""
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not isinstance(approval, _Approval):
        raise TestSetLocked("the MNIST test files are locked: only evaluate-test may open them, "
                            "after every official-evaluation gate has passed")
    img_name, lab_name = SPLIT_FILES[split]
    images, img_info = read_verified_idx(Path(data_dir) / img_name)
    labels, lab_info = read_verified_idx(Path(data_dir) / lab_name)
    if images.shape[0] != labels.shape[0]:
        raise ValueError(f"{split}: {images.shape[0]} images but {labels.shape[0]} labels")
    files = {"images": img_info, "labels": lab_info}
    return RawMNIST(torch.from_numpy(images.copy()), torch.from_numpy(labels.astype(np.int64)), files)


def synthetic_mnist(n, seed=12345):
    """MNIST-shaped learnable synthetic data (class prototypes + noise), uint8."""
    g = torch.Generator().manual_seed(seed)
    protos = (torch.rand(10, 28, 28, generator=g) > 0.7).float()
    labels = torch.arange(n) % 10
    noise = torch.rand(n, 28, 28, generator=g)
    images = ((0.75 * protos[labels] + 0.35 * noise).clamp(0, 1) * 255).to(torch.uint8)
    return RawMNIST(images, labels.long(), {"synthetic": {"n": n, "seed": seed}})


def to_tensor_dataset(raw, indices=None):
    x = raw.data.float().div(255.0).view(len(raw), -1)
    y = raw.targets
    if indices is not None:
        x, y = x[indices], y[indices]
    return TensorDataset(x, y)


# ---------------------------------------------------------------- model
def make_ann(hidden=100):
    return nn.Sequential(nn.Linear(784, hidden, bias=False), nn.ReLU(), nn.Linear(hidden, 10, bias=False))


def make_snn_shell(hidden=100):
    """Module structure of a converted model, for loading frozen SNN checkpoints."""
    return nn.Sequential(nn.Linear(784, hidden, bias=False), IFNeuron(1.0), nn.Linear(hidden, 10, bias=False))


def train_ann(model, train_ds, val_loader, cfg, seed, device):
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["ann_lr"])
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["ann_epochs"])
             if cfg.get("ann_schedule") == "cosine" else None)
    crit = nn.CrossEntropyLoss()
    history, best = [], (-1.0, None, 0)
    for epoch in range(cfg["ann_epochs"]):
        model.train()
        tot = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * y.size(0)
        if sched is not None:
            sched.step()
        val = evaluate(model, val_loader, device=device)["accuracy"]
        history.append({"epoch": epoch + 1, "train_loss": tot / len(train_ds), "val_accuracy": val})
        if val > best[0]:  # ties keep the earlier epoch
            best = (val, copy.deepcopy(model.state_dict()), epoch + 1)
    model.load_state_dict(best[1])
    return model.eval(), history, best[2]


def extract_mlp(snn):
    leaves = [m for m in snn.modules() if not list(m.children())]
    W = [m.weight.detach().double().cpu().numpy() for m in leaves if isinstance(m, nn.Linear)]
    th = [m.thresh.detach().double().cpu().numpy() for m in leaves if isinstance(m, IFNeuron)]
    return W, th


# ---------------------------------------------------------------- reference check and gate
def reference_check(snn, x, T, encoding):
    """Spike-for-spike comparison: torch float64 copy vs the NumPy float64 reference.

    Layer counts and spike shapes are compared explicitly; spikes are compared
    only when both match (no zip() truncation). Prediction agreement of the
    float32 production model with the reference is a reported diagnostic.
    """
    W, th = extract_mlp(snn)
    ref = simulate_if_network(W, th, x.double().numpy(), T, encoding=encoding)
    snn64 = copy.deepcopy(snn).double().cpu().eval()
    res = run_snn(snn64, x.double(), T, encoding=encoding, record=True)
    names = [n for n, m in snn64.named_modules() if isinstance(m, IFNeuron)]
    torch_traces = [res.spikes[n].numpy() for n in names]
    ref_traces = list(ref["spikes"])
    shapes_t = [list(a.shape) for a in torch_traces]
    shapes_r = [list(a.shape) for a in ref_traces]
    comparable = len(torch_traces) == len(ref_traces) and shapes_t == shapes_r
    mism = (sum(int((a != b).sum()) for a, b in zip(torch_traces, ref_traces)) if comparable else None)
    out64, ref_out = res.output.numpy(), np.asarray(ref["output"])
    out32 = run_snn(copy.deepcopy(snn).float().cpu().eval(), x.float(), T, encoding=encoding).output.numpy()
    finite = bool(np.isfinite(out64).all() and np.isfinite(ref_out).all() and np.isfinite(out32).all())
    same_out_shape = out64.shape == ref_out.shape
    return {
        "T": T, "encoding": encoding, "n_samples": int(x.shape[0]),
        "n_if_layers_torch": len(torch_traces), "n_if_layers_reference": len(ref_traces),
        "spike_shapes_torch": shapes_t, "spike_shapes_reference": shapes_r,
        "spike_mismatches_float64": mism,
        "spike_elements": int(sum(a.size for a in ref_traces)),
        "total_spikes_reference": int(sum(int(a.sum()) for a in ref_traces)),
        "outputs_finite": finite,
        "max_abs_output_diff_float64": (float(np.abs(out64 - ref_out).max())
                                        if same_out_shape and finite else None),
        "prediction_agreement_float32_vs_reference": (float((out32.argmax(1) == ref_out.argmax(1)).mean())
                                                      if same_out_shape else None),
    }


def reference_gate(checks_by_seed, cfg):
    """List of failures (empty = pass) for the reference checks of all seeds.

    Requires: exactly the protocol seeds; per seed exactly one check for every
    (T, encoding) in T_grid x {encoding, reference_encoding}; the protocol sample
    count; one IF layer in both implementations with spike shape
    (T, n_samples, hidden_units); spike_elements = T * n_samples * hidden_units;
    zero float64 spike mismatches; finite outputs; output difference within
    OUTPUT_TOL_FLOAT64. Float32 prediction agreement is not gated.
    """
    failures = []
    seeds = sorted(str(s) for s in cfg["seeds"])
    if sorted(checks_by_seed) != seeds:
        failures.append(f"reference checks for seeds {sorted(checks_by_seed)}, expected {seeds}")
    expected = {(T, enc) for T in cfg["T_grid"] for enc in (cfg["encoding"], cfg["reference_encoding"])}
    n, h = cfg["reference_samples"], cfg["hidden_units"]
    for seed in seeds:
        checks = checks_by_seed.get(seed) or []
        keys = [(c.get("T"), c.get("encoding")) for c in checks]
        if len(keys) != len(set(keys)) or set(keys) != expected:
            failures.append(f"seed {seed}: checks for {sorted(keys)}, expected exactly {sorted(expected)}")
        for c in checks:
            tag = f"seed {seed} T={c.get('T')} {c.get('encoding')}"
            T = c.get("T")
            if c.get("n_samples") != n:
                failures.append(f"{tag}: n_samples {c.get('n_samples')}, expected {n}")
            if c.get("n_if_layers_torch") != 1 or c.get("n_if_layers_reference") != 1:
                failures.append(f"{tag}: IF layer count torch={c.get('n_if_layers_torch')} "
                                f"reference={c.get('n_if_layers_reference')}, expected 1 and 1")
            want_shape = [[T, n, h]]
            if c.get("spike_shapes_torch") != want_shape or c.get("spike_shapes_reference") != want_shape:
                failures.append(f"{tag}: spike shapes torch={c.get('spike_shapes_torch')} "
                                f"reference={c.get('spike_shapes_reference')}, expected {want_shape}")
            if isinstance(T, int) and c.get("spike_elements") != T * n * h:
                failures.append(f"{tag}: spike_elements {c.get('spike_elements')}, expected {T * n * h}")
            if c.get("spike_mismatches_float64") != 0:
                failures.append(f"{tag}: float64 spike mismatches = {c.get('spike_mismatches_float64')}")
            if c.get("outputs_finite") is not True:
                failures.append(f"{tag}: non-finite outputs")
            d = c.get("max_abs_output_diff_float64")
            if not isinstance(d, (int, float)) or not d <= OUTPUT_TOL_FLOAT64:
                failures.append(f"{tag}: max |output diff| {d} exceeds {OUTPUT_TOL_FLOAT64}")
    return failures


# ---------------------------------------------------------------- statistics and selection
def mean_std(values):
    return {"mean": statistics.mean(values), "std_sample": statistics.stdev(values) if len(values) > 1 else None,
            "n": len(values), "values": values}


def select_T(ann_val_mean, snn_val_mean_by_T, grid, max_gap):
    for T in grid:
        if ann_val_mean - snn_val_mean_by_T[T] <= max_gap:
            return T, True
    return max(grid), False


def aggregate_and_select(record, cfg):
    seeds = [str(s) for s in cfg["seeds"]]
    T_all = cfg["T_grid"] + cfg["T_diagnostic"]
    agg = {"ann_val": mean_std([record["seeds"][s]["ann_val_accuracy"] for s in seeds]), "snn_val": {}}
    for enc in (cfg["encoding"], cfg["reference_encoding"]):
        agg["snn_val"][enc] = {str(T): mean_std([record["seeds"][s]["snn_val_accuracy"][enc][str(T)] for s in seeds])
                               for T in T_all}
    rate_means = {T: agg["snn_val"][cfg["encoding"]][str(T)]["mean"] for T in cfg["T_grid"]}
    T_star, met = select_T(agg["ann_val"]["mean"], rate_means, cfg["T_grid"], cfg["targets"]["gap_mean_max_pp"])
    selection = {"T_star": T_star, "validation_target_met": met,
                 "val_gap_by_T": {str(T): agg["ann_val"]["mean"] - rate_means[T] for T in cfg["T_grid"]}}
    return agg, selection


# ---------------------------------------------------------------- git state
def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except Exception:
        return None


def git_clean():
    """True when the working tree has no modified, staged or untracked (non-ignored) files."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal"], cwd=REPO,
                             capture_output=True, text=True, check=True, timeout=10).stdout
    except Exception:
        return None
    return out.strip() == ""


def protocol_doc_sha256():
    return hashlib.sha256(PROTOCOL_DOC.read_bytes()).hexdigest() if PROTOCOL_DOC.exists() else None


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1))


def _new_dir(path, what):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{what} {path} already exists: choose a new location (no overwriting)")
    path.mkdir(parents=True)
    return path


# ---------------------------------------------------------------- phase 1: develop
def develop(args, log):
    cfg = copy.deepcopy(PROTOCOL)
    overrides = {}
    for k in OVERRIDABLE:
        v = getattr(args, k)
        if v is not None and v != cfg[k]:
            overrides[k] = v
            cfg[k] = v
    conformant = not overrides and args.synthetic is None
    device = torch.device(cfg["device"])
    out = _new_dir(args.out_dir, "output directory")

    raw = synthetic_mnist(args.synthetic) if args.synthetic else load_mnist(args.data_dir, "train")
    n_val = cfg["n_val"] if not args.synthetic else max(10, args.synthetic // 12)
    train_idx, val_idx = split_indices(len(raw), n_val, cfg["split_seed"])
    assert_disjoint(train_idx, val_idx)
    if not args.synthetic:
        assert len(train_idx) == cfg["n_train"] and len(val_idx) == cfg["n_val"]
    train_ds, val_ds = to_tensor_dataset(raw, train_idx), to_tensor_dataset(raw, val_idx)
    val_loader = DataLoader(val_ds, batch_size=500, shuffle=False)
    x_ref = val_ds.tensors[0][:cfg["reference_samples"]]

    record = {
        "phase": "develop",
        "protocol": cfg, "protocol_conformant": conformant, "overrides": overrides,
        "mode": "synthetic-smoke" if args.synthetic else "mnist",
        "protocol_doc_sha256": protocol_doc_sha256(),
        "provenance": provenance({"device": str(device), "argv": args.argv,
                                  "git_clean_including_untracked": git_clean()}),
        "data": {"train_files": raw.files, "train_fingerprint": dataset_fingerprint(raw),
                 "split": {"split_seed": cfg["split_seed"], "n_train": len(train_idx), "n_val": len(val_idx),
                           "train_index_sha256": nc.evaluation.index_hash(train_idx),
                           "val_index_sha256": nc.evaluation.index_hash(val_idx)},
                 "test_set_loaded": False},
        "seeds": {}, "checkpoints": {},
    }
    T_all = cfg["T_grid"] + cfg["T_diagnostic"]
    t0 = time.time()
    for seed in cfg["seeds"]:
        log(f"=== seed {seed}")
        set_seed(seed)
        ann, hist, best_epoch = train_ann(make_ann(cfg["hidden_units"]).to(device), train_ds, val_loader, cfg,
                                          seed, device)
        ann_val = evaluate(ann, val_loader, device=device)["accuracy"]
        log(f"  ANN val {ann_val:.2f}% (best epoch {best_epoch})")
        train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                                  generator=torch.Generator().manual_seed(1000 + seed))
        snn, stats = nc.convert(copy.deepcopy(ann), train_loader, val_loader=val_loader,
                                qcfs_epochs=cfg["qcfs_epochs"], if_epochs=cfg["if_epochs"],
                                strategy="qcfs_if_ft", channel_wise=cfg["channel_wise"], device=device,
                                verbose=not args.quiet, T=cfg["T_finetune"], encoding=cfg["encoding"],
                                qcfs_lr=cfg["qcfs_lr"], qcfs_lambda_lr=cfg["qcfs_lambda_lr"],
                                if_lr=cfg["if_lr"], qcfs_L=cfg["qcfs_L"])
        check_target_profile(snn, "spinnaker")
        val_snn = {enc: {T: evaluate(snn, val_loader, T=T, encoding=enc, device=device)["accuracy"] for T in T_all}
                   for enc in (cfg["encoding"], cfg["reference_encoding"])}
        log("  SNN val (rate): " + ", ".join(f"T={T}: {a:.2f}" for T, a in val_snn[cfg["encoding"]].items()))
        refs = [reference_check(snn.cpu(), x_ref, T, enc) for enc in (cfg["encoding"], cfg["reference_encoding"])
                for T in cfg["T_grid"]]
        ckpt = {}
        for kind, model in (("ann", ann), ("snn", snn)):
            path = out / f"{kind}_seed{seed}.pt"
            torch.save(model.state_dict(), path)
            ckpt[kind] = {"file": path.name, "sha256": sha256_file(path)}
        record["checkpoints"][str(seed)] = ckpt
        record["seeds"][str(seed)] = {
            "ann_history": hist, "ann_best_epoch": best_epoch, "ann_val_accuracy": ann_val,
            "conversion": {k: stats[k] for k in ("strategy", "selection", "T", "encoding", "learning_rates",
                                                 "qcfs_L", "thresholds_by_layer", "qcfs_val_accuracy",
                                                 "if_val_accuracy")},
            "snn_val_accuracy": {enc: {str(T): a for T, a in d.items()} for enc, d in val_snn.items()},
            "reference_check": refs, "spinnaker_profile": "pass (format only)",
        }

    agg, selection = aggregate_and_select(record, cfg)
    record["aggregate_validation"] = agg
    record["selection"] = selection
    gate = reference_gate({s: v["reference_check"] for s, v in record["seeds"].items()}, cfg)
    record["reference_gate"] = {"pass": not gate, "failures": gate, "output_tolerance_float64": OUTPUT_TOL_FLOAT64}
    log(f"Selected T* = {selection['T_star']} (validation target met: {selection['validation_target_met']})")
    log(f"Reference gate: {'PASS' if not gate else 'FAIL'}" + ("" if not gate else f" ({len(gate)} failures)"))
    record["runtime_s"] = time.time() - t0
    _write_json(out / "run.json", record)
    log(f"wrote {out / 'run.json'}")
    return record


# ---------------------------------------------------------------- phase 2: official test evaluation
def preflight(args, log):
    """Every gate that must pass before the test files may be opened.

    Returns (failures, context). Never touches the test files.
    """
    failures = []
    run_dir = Path(args.run_dir)
    run_json = run_dir / "run.json"
    if not run_json.is_file():
        return [f"{run_json} not found"], None
    rec = json.loads(run_json.read_text())

    # 1. protocol document and implementation commit
    doc_sha = protocol_doc_sha256()
    if args.protocol_sha256 != doc_sha:
        failures.append(f"--protocol-sha256 {args.protocol_sha256} != current protocol document {doc_sha}")
    if rec.get("protocol_doc_sha256") != args.protocol_sha256:
        failures.append(f"develop run used protocol document {rec.get('protocol_doc_sha256')}, "
                        f"not {args.protocol_sha256}")
    head = git_head()
    if head is None or head != args.approved_commit:
        failures.append(f"HEAD {head} != approved commit {args.approved_commit}")
    if git_clean() is not True:
        failures.append("working tree is not clean (modified, staged or untracked files)")
    prov = rec.get("provenance", {})
    if prov.get("git_commit") != args.approved_commit:
        failures.append(f"develop run commit {prov.get('git_commit')} != approved commit {args.approved_commit}")
    if prov.get("git_dirty") is not False or prov.get("git_clean_including_untracked") is not True:
        failures.append("develop run was not made from a clean working tree")
    if prov.get("device") != "cpu":
        failures.append(f"develop run device {prov.get('device')!r}, protocol requires 'cpu'")

    # 2. the develop run is protocol-conformant
    if rec.get("phase") != "develop" or rec.get("mode") != "mnist":
        failures.append(f"run phase/mode {rec.get('phase')}/{rec.get('mode')}, expected develop/mnist")
    if rec.get("protocol_conformant") is not True or rec.get("overrides") != {}:
        failures.append(f"develop run not protocol-conformant (overrides: {rec.get('overrides')})")
    if rec.get("protocol") != PROTOCOL:
        failures.append("develop run protocol differs from the current PROTOCOL")
    if (rec.get("data") or {}).get("test_set_loaded") is not False:
        failures.append("develop run record does not show test_set_loaded = false")
    cfg = PROTOCOL
    seeds = [str(s) for s in cfg["seeds"]]
    if sorted((rec.get("seeds") or {}).keys()) != sorted(seeds):
        failures.append(f"develop run seeds {sorted((rec.get('seeds') or {}).keys())}, expected {seeds}")
        return failures, None

    # 3. no earlier attempt on this run
    if (run_dir / ATTEMPT_MARKER).exists():
        failures.append(f"{run_dir / ATTEMPT_MARKER} exists: this run's test evaluation was already attempted")

    # 4. training data identity and split
    try:
        raw = load_mnist(args.data_dir, "train")
    except Exception as e:  # noqa: BLE001 - reported as a gate failure
        failures.append(f"training files: {e}")
        return failures, None
    data = rec.get("data", {})
    for part in ("images", "labels"):
        got, want = raw.files[part]["sha256"], (data.get("train_files", {}).get(part) or {}).get("sha256")
        if got != want:
            failures.append(f"training {part} SHA-256 {got} != develop run {want}")
    if dataset_fingerprint(raw) != data.get("train_fingerprint"):
        failures.append("training-set fingerprint differs from the develop run")
    train_idx, val_idx = split_indices(len(raw), cfg["n_val"], cfg["split_seed"])
    split = data.get("split", {})
    if (nc.evaluation.index_hash(train_idx) != split.get("train_index_sha256")
            or nc.evaluation.index_hash(val_idx) != split.get("val_index_sha256")):
        failures.append("train/validation split differs from the develop run")
    val_ds = to_tensor_dataset(raw, val_idx)
    val_loader = DataLoader(val_ds, batch_size=500, shuffle=False)

    # 5. frozen checkpoints
    models = {}
    for s in seeds:
        entry = (rec.get("checkpoints") or {}).get(s) or {}
        loaded = {}
        for kind in ("ann", "snn"):
            meta = entry.get(kind) or {}
            path = run_dir / str(meta.get("file", f"{kind}_seed{s}.pt"))
            if not path.is_file():
                failures.append(f"checkpoint {path} missing")
                continue
            if sha256_file(path) != meta.get("sha256"):
                failures.append(f"checkpoint {path.name} SHA-256 does not match run.json")
                continue
            model = make_ann(cfg["hidden_units"]) if kind == "ann" else make_snn_shell(cfg["hidden_units"])
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            loaded[kind] = model.eval()
        if len(loaded) == 2:
            models[s] = loaded
    if len(models) != len(seeds):
        return failures, None

    # 6. reference gate: recorded checks, then a fresh re-run on the frozen checkpoints
    recorded = {s: rec["seeds"][s].get("reference_check") for s in seeds}
    failures += [f"recorded reference checks: {f}" for f in reference_gate(recorded, cfg)]
    if (rec.get("reference_gate") or {}).get("pass") is not True:
        failures.append("develop run reference gate did not pass")
    x_ref = val_ds.tensors[0][:cfg["reference_samples"]]
    fresh = {s: [reference_check(models[s]["snn"], x_ref, T, enc)
                 for enc in (cfg["encoding"], cfg["reference_encoding"]) for T in cfg["T_grid"]] for s in seeds}
    failures += [f"fresh reference checks: {f}" for f in reference_gate(fresh, cfg)]
    for s in seeds:
        for a, b in zip(fresh[s], recorded[s] or []):
            if a != b:
                failures.append(f"seed {s} T={a['T']} {a['encoding']}: fresh reference check differs from run.json")

    # 7. the frozen checkpoints reproduce the recorded validation results; T* recomputed
    agg, selection = aggregate_and_select(rec, cfg)
    if selection != rec.get("selection"):
        failures.append(f"recomputed selection {selection} != recorded {rec.get('selection')}")
    T_star = rec.get("selection", {}).get("T_star")
    for s in seeds:
        ann_val = evaluate(models[s]["ann"], val_loader, device="cpu")["accuracy"]
        if ann_val != rec["seeds"][s]["ann_val_accuracy"]:
            failures.append(f"seed {s}: ANN validation {ann_val} != recorded {rec['seeds'][s]['ann_val_accuracy']}")
        snn_val = evaluate(models[s]["snn"], val_loader, T=T_star, encoding=cfg["encoding"], device="cpu")["accuracy"]
        want = rec["seeds"][s]["snn_val_accuracy"][cfg["encoding"]].get(str(T_star))
        if snn_val != want:
            failures.append(f"seed {s}: SNN validation at T*={T_star} {snn_val} != recorded {want}")
    ctx = {"record": rec, "models": models, "T_star": T_star, "seeds": seeds,
           "fresh_reference_checks": fresh, "train_files": raw.files}
    return failures, ctx


def evaluate_test(args, log):
    out = _new_dir(args.out_dir, "output directory")
    attempt_path = out / "attempt.json"
    attempt = {"phase": "evaluate-test", "status": "preflight", "run_dir": str(Path(args.run_dir).resolve()),
               "approved_commit": args.approved_commit, "protocol_sha256": args.protocol_sha256,
               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "provenance": provenance({"device": "cpu", "argv": args.argv,
                                         "git_clean_including_untracked": git_clean()}),
               "test_set_loaded": False}
    _write_json(attempt_path, attempt)
    failures, ctx = preflight(args, log)
    if failures:
        attempt.update({"status": "refused", "failures": failures})
        _write_json(attempt_path, attempt)
        for f in failures:
            log(f"  GATE FAILED: {f}")
        raise SystemExit(f"official evaluation refused: {len(failures)} gate failure(s); see {attempt_path}")

    run_dir = Path(args.run_dir)
    marker = {"status": "started", "attempt": str(attempt_path.resolve()), "approved_commit": args.approved_commit,
              "started_utc": attempt["started_utc"]}
    with open(run_dir / ATTEMPT_MARKER, "x") as fh:  # exclusive create: one attempt per develop run
        fh.write(json.dumps(marker, indent=1))
    attempt.update({"status": "test-access", "preflight": "pass",
                    "fresh_reference_checks": ctx["fresh_reference_checks"], "train_files": ctx["train_files"]})
    _write_json(attempt_path, attempt)

    cfg, T_star, seeds, models = PROTOCOL, ctx["T_star"], ctx["seeds"], ctx["models"]
    test_raw = load_mnist(args.data_dir, "test", approval=_issue_approval(run_dir))
    attempt["test_set_loaded"] = True
    attempt["test_files"] = test_raw.files
    attempt["test_fingerprint"] = dataset_fingerprint(test_raw)
    if len(test_raw) != cfg["n_test"]:
        raise SystemExit(f"test set has {len(test_raw)} images, expected {cfg['n_test']}")
    test_loader = DataLoader(to_tensor_dataset(test_raw), batch_size=500, shuffle=False)
    ann_t = [evaluate(models[s]["ann"], test_loader, device="cpu")["accuracy"] for s in seeds]
    snn_t = [evaluate(models[s]["snn"], test_loader, T=T_star, encoding=cfg["encoding"], device="cpu")["accuracy"]
             for s in seeds]
    ann_s, snn_s = mean_std(ann_t), mean_std(snn_t)
    gap = ann_s["mean"] - snn_s["mean"]
    tg = cfg["targets"]
    gate = {"ann_mean_ok": ann_s["mean"] >= tg["ann_mean_accuracy_min"], "gap_ok": gap <= tg["gap_mean_max_pp"],
            "T_ok": T_star <= tg["T_max"]}
    gate["pass"] = all(gate.values())
    attempt.update({"status": "completed", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "test": {"n_images": len(test_raw), "T_star": T_star, "encoding": cfg["encoding"],
                             "seeds": [int(s) for s in seeds], "ann": ann_s, "snn": snn_s,
                             "gap_mean_pp": gap, "gate": gate}})
    _write_json(attempt_path, attempt)
    marker.update({"status": "completed", "finished_utc": attempt["finished_utc"], "gate_pass": gate["pass"]})
    (run_dir / ATTEMPT_MARKER).write_text(json.dumps(marker, indent=1))
    log(f"TEST (n={len(test_raw)}, T*={T_star}): ANN {ann_s['mean']:.2f} ± {ann_s['std_sample']:.2f}, "
        f"SNN {snn_s['mean']:.2f} ± {snn_s['std_sample']:.2f}, gap {gap:.2f} pp, gate "
        f"{'PASS' if gate['pass'] else 'FAIL'}")
    return attempt


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="C7 MNIST MLP conversion benchmark (see docs/C7_MNIST_PROTOCOL.md)")
    sub = ap.add_subparsers(dest="phase", required=True)
    dev = sub.add_parser("develop", help="training + validation only (test files never opened)")
    src = dev.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="directory with the canonical compressed MNIST IDX files")
    src.add_argument("--synthetic", type=int, metavar="N", help="smoke mode: N synthetic samples")
    dev.add_argument("--out-dir", required=True, help="new run directory (must not exist)")
    dev.add_argument("--quiet", action="store_true")
    for k in OVERRIDABLE:
        if k == "seeds":
            dev.add_argument("--seeds", type=int, nargs="+")
        elif k == "if_lr":
            dev.add_argument("--if-lr", type=float)
        else:
            dev.add_argument("--" + k.replace("_", "-"), type=int)
    ev = sub.add_parser("evaluate-test", help="the single official test evaluation of a develop run")
    ev.add_argument("--run-dir", required=True, help="develop run directory with frozen checkpoints")
    ev.add_argument("--data-dir", required=True)
    ev.add_argument("--out-dir", required=True, help="new directory for the attempt record (must not exist)")
    ev.add_argument("--protocol-sha256", required=True, help="SHA-256 of docs/C7_MNIST_PROTOCOL.md")
    ev.add_argument("--approved-commit", required=True, help="full SHA of the approved implementation commit")
    ev.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    args.argv = sys.argv[1:] if argv is None else list(argv)
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, flush=True))
    return develop(args, log) if args.phase == "develop" else evaluate_test(args, log)


if __name__ == "__main__":
    main()
