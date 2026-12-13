"""
C7 — MNIST 784-100-10 bias-free MLP: ANN training, ANN->SNN conversion, and
validation-based timestep selection. Protocol: docs/C7_MNIST_PROTOCOL.md.

Default run (training + validation only; the MNIST test files are never opened):
    python scripts/experiments/mnist_mlp_convert.py --data-dir DIR --out-dir OUT

DIR holds the MNIST IDX files (train-images-idx3-ubyte[.gz], train-labels-idx1-ubyte[.gz]).
The final 10,000-image test evaluation runs only with
    --evaluate-test --protocol-sha256 <SHA-256 of docs/C7_MNIST_PROTOCOL.md>
so it is tied to the reviewed protocol version, and only after T has been
selected on validation in the same run.

Smoke mode (no data needed): --synthetic N generates MNIST-shaped synthetic data.
Any hyperparameter override marks the run "protocol_conformant": false.
"""
import argparse
import copy
import gzip
import hashlib
import json
import statistics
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

# ---------------------------------------------------------------- pre-registered protocol
PROTOCOL = {
    "architecture": "784-100-10 MLP, ReLU, bias=False",
    "seeds": [0, 1, 2],
    "split_seed": 0,
    "n_train": 55000,
    "n_val": 5000,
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
}
OVERRIDABLE = ["ann_epochs", "qcfs_epochs", "if_epochs", "T_finetune", "if_lr", "qcfs_L", "seeds",
               "reference_samples"]

MNIST_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


# ---------------------------------------------------------------- data
class RawMNIST:
    """MNIST split as uint8 images (N, 28, 28) and int64 labels, plus file hashes."""

    def __init__(self, data, targets, files):
        self.data, self.targets, self.files = data, targets, files

    def __len__(self):
        return len(self.targets)


def _read_idx(path):
    raw = path.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    sha = hashlib.sha256(raw).hexdigest()
    buf = gzip.decompress(raw) if path.suffix == ".gz" else raw
    magic = int.from_bytes(buf[:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(buf[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    arr = np.frombuffer(buf, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)
    return arr, {"file": path.name, "md5": md5, "sha256": sha,
                 "md5_matches_published": MNIST_MD5.get(path.name) in (None, md5)}


def load_mnist(data_dir, split):
    prefix = "train" if split == "train" else "t10k"
    files = {}
    out = []
    for kind in ("images-idx3-ubyte", "labels-idx1-ubyte"):
        for name in (f"{prefix}-{kind}.gz", f"{prefix}-{kind}"):
            p = Path(data_dir) / name
            if p.exists():
                arr, info = _read_idx(p)
                if p.suffix == ".gz" and not info["md5_matches_published"]:
                    raise RuntimeError(f"{name}: MD5 {info['md5']} does not match the published MNIST file")
                files[kind] = info
                out.append(arr)
                break
        else:
            raise FileNotFoundError(f"{prefix}-{kind}[.gz] not found in {data_dir}")
    images, labels = out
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
def make_ann():
    return nn.Sequential(nn.Linear(784, 100, bias=False), nn.ReLU(), nn.Linear(100, 10, bias=False))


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


def reference_check(snn, x, T, encoding):
    """Spike-for-spike comparison: torch float64 copy vs NumPy float64 reference;
    plus prediction agreement of the float32 production model with the reference."""
    W, th = extract_mlp(snn)
    ref = simulate_if_network(W, th, x.double().numpy(), T, encoding=encoding)
    snn64 = copy.deepcopy(snn).double().cpu().eval()
    res = run_snn(snn64, x.double(), T, encoding=encoding, record=True)
    names = [n for n, m in snn64.named_modules() if isinstance(m, IFNeuron)]
    mism = sum(int((res.spikes[n].numpy() != tr).sum()) for n, tr in zip(names, ref["spikes"]))
    total = sum(tr.size for tr in ref["spikes"])
    out32 = run_snn(copy.deepcopy(snn).float().cpu().eval(), x.float(), T, encoding=encoding).output
    return {
        "T": T, "encoding": encoding, "n_samples": int(x.shape[0]),
        "spike_mismatches_float64": mism, "spike_elements": int(total),
        "total_spikes_reference": int(sum(int(tr.sum()) for tr in ref["spikes"])),
        "max_abs_output_diff_float64": float(np.abs(res.output.numpy() - ref["output"]).max()),
        "prediction_agreement_float32_vs_reference": float(
            (out32.argmax(1).numpy() == ref["output"].argmax(1)).mean()),
    }


def mean_std(values):
    return {"mean": statistics.mean(values), "std_sample": statistics.stdev(values) if len(values) > 1 else None,
            "n": len(values), "values": values}


def select_T(ann_val_mean, snn_val_mean_by_T, grid, max_gap):
    for T in grid:
        if ann_val_mean - snn_val_mean_by_T[T] <= max_gap:
            return T, True
    return max(grid), False


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description="C7 MNIST MLP conversion benchmark (see docs/C7_MNIST_PROTOCOL.md)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="directory with MNIST IDX files")
    src.add_argument("--synthetic", type=int, metavar="N", help="smoke mode: N synthetic samples")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--quiet", action="store_true")
    for k in OVERRIDABLE:
        if k == "seeds":
            ap.add_argument("--seeds", type=int, nargs="+")
        elif k == "if_lr":
            ap.add_argument("--if-lr", type=float)
        else:
            ap.add_argument("--" + k.replace("_", "-"), type=int)
    ap.add_argument("--evaluate-test", action="store_true", help="final test evaluation (gated)")
    ap.add_argument("--protocol-sha256", help="SHA-256 of docs/C7_MNIST_PROTOCOL.md (required with --evaluate-test)")
    args = ap.parse_args(argv)

    cfg = dict(PROTOCOL)
    overrides = {}
    for k in OVERRIDABLE:
        v = getattr(args, k)
        if v is not None and v != cfg[k]:
            overrides[k] = v
            cfg[k] = v
    conformant = not overrides and args.synthetic is None

    if args.evaluate_test:
        doc_sha = hashlib.sha256(PROTOCOL_DOC.read_bytes()).hexdigest()
        if args.protocol_sha256 != doc_sha:
            ap.error(f"--evaluate-test needs --protocol-sha256 {doc_sha} (the reviewed protocol document)")
        if not conformant:
            ap.error("--evaluate-test is only allowed for a protocol-conformant run on real MNIST")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, flush=True))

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
        "protocol": cfg, "protocol_conformant": conformant, "overrides": overrides,
        "mode": "synthetic-smoke" if args.synthetic else "mnist",
        "protocol_doc_sha256": hashlib.sha256(PROTOCOL_DOC.read_bytes()).hexdigest() if PROTOCOL_DOC.exists() else None,
        "provenance": provenance({"device": str(device), "argv": sys.argv[1:] if argv is None else argv}),
        "data": {"train_files": raw.files, "train_fingerprint": dataset_fingerprint(raw),
                 "split": {"split_seed": cfg["split_seed"], "n_train": len(train_idx), "n_val": len(val_idx),
                           "train_index_sha256": nc.evaluation.index_hash(train_idx),
                           "val_index_sha256": nc.evaluation.index_hash(val_idx)},
                 "test_set_loaded": False},
        "seeds": {},
    }
    T_all = cfg["T_grid"] + cfg["T_diagnostic"]
    t0 = time.time()
    snns = {}
    for seed in cfg["seeds"]:
        log(f"=== seed {seed}")
        set_seed(seed)
        ann, hist, best_epoch = train_ann(make_ann().to(device), train_ds, val_loader, cfg, seed, device)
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
        torch.save(ann.state_dict(), out / f"ann_seed{seed}.pt")
        torch.save(snn.state_dict(), out / f"snn_seed{seed}.pt")
        snns[seed] = (ann, snn)
        record["seeds"][str(seed)] = {
            "ann_history": hist, "ann_best_epoch": best_epoch, "ann_val_accuracy": ann_val,
            "conversion": {k: stats[k] for k in ("strategy", "selection", "T", "encoding", "learning_rates",
                                                 "qcfs_L", "thresholds_by_layer", "qcfs_val_accuracy",
                                                 "if_val_accuracy")},
            "snn_val_accuracy": {enc: {str(T): a for T, a in d.items()} for enc, d in val_snn.items()},
            "reference_check": refs, "spinnaker_profile": "pass (format only)",
        }

    seeds = [str(s) for s in cfg["seeds"]]
    agg = {"ann_val": mean_std([record["seeds"][s]["ann_val_accuracy"] for s in seeds]), "snn_val": {}}
    for enc in (cfg["encoding"], cfg["reference_encoding"]):
        agg["snn_val"][enc] = {str(T): mean_std([record["seeds"][s]["snn_val_accuracy"][enc][str(T)] for s in seeds])
                               for T in T_all}
    rate_means = {T: agg["snn_val"][cfg["encoding"]][str(T)]["mean"] for T in cfg["T_grid"]}
    T_star, met = select_T(agg["ann_val"]["mean"], rate_means, cfg["T_grid"], cfg["targets"]["gap_mean_max_pp"])
    record["aggregate_validation"] = agg
    record["selection"] = {"T_star": T_star, "validation_target_met": met,
                           "val_gap_by_T": {str(T): agg["ann_val"]["mean"] - rate_means[T] for T in cfg["T_grid"]}}
    log(f"Selected T* = {T_star} (validation target met: {met})")

    if args.evaluate_test:
        test_raw = load_mnist(args.data_dir, "test")
        record["data"]["test_set_loaded"] = True
        record["data"]["test_files"] = test_raw.files
        record["data"]["test_fingerprint"] = dataset_fingerprint(test_raw)
        assert len(test_raw) == 10000
        test_loader = DataLoader(to_tensor_dataset(test_raw), batch_size=500, shuffle=False)
        ann_t = [evaluate(snns[s][0], test_loader, device=device)["accuracy"] for s in cfg["seeds"]]
        snn_t = [evaluate(snns[s][1], test_loader, T=T_star, encoding=cfg["encoding"], device=device)["accuracy"]
                 for s in cfg["seeds"]]
        ann_s, snn_s = mean_std(ann_t), mean_std(snn_t)
        gap = ann_s["mean"] - snn_s["mean"]
        tg = cfg["targets"]
        record["test"] = {"n_images": 10000, "T_star": T_star, "ann": ann_s, "snn": snn_s, "gap_mean_pp": gap,
                          "gate": {"ann_mean_ok": ann_s["mean"] >= tg["ann_mean_accuracy_min"],
                                   "gap_ok": gap <= tg["gap_mean_max_pp"], "T_ok": T_star <= tg["T_max"]}}
        record["test"]["gate"]["pass"] = all(record["test"]["gate"].values())

    record["runtime_s"] = time.time() - t0
    (out / "run.json").write_text(json.dumps(record, indent=1))
    log(f"wrote {out / 'run.json'}")
    return record


if __name__ == "__main__":
    main()
