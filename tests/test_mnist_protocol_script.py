"""
C7 — tests for scripts/experiments/mnist_mlp_convert.py.

Synthetic data only; the real MNIST files are never read. A "synthetic
canonical world" writes MNIST-shaped .gz IDX files under the canonical names
and pins their hashes in place of the real ones (monkeypatch), so the full
develop -> evaluate-test path runs end to end: the positive control proves the
official path works when every gate passes; the negative controls prove each
gate failure stops the run before any test file is read.
"""
import copy
import gzip
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import neurocuda.evaluation as nc_evaluation

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "experiments" / "mnist_mlp_convert.py"
FAKE_COMMIT = "c7" * 20


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("mnist_mlp_convert", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- protocol constants
def test_protocol_constants_match_owner_decisions(mod):
    p = mod.PROTOCOL
    assert p["seeds"] == [0, 1, 2] and p["n_train"] == 55000 and p["n_val"] == 5000 and p["n_test"] == 10000
    assert p["T_grid"] == [4, 8, 16, 32, 64] and p["T_diagnostic"] == [128]
    assert p["targets"] == {"ann_mean_accuracy_min": 97.0, "gap_mean_max_pp": 1.0, "T_max": 64}
    assert p["encoding"] == "rate" and p["reference_encoding"] == "analog"
    assert p["ann_epochs"] == 20 and p["ann_schedule"] == "constant" and p["device"] == "cpu"
    assert p["architecture"].startswith("784-100-10") and "bias=False" in p["architecture"]
    assert mod.OUTPUT_TOL_FLOAT64 == 1e-9


def test_selection_rule(mod):
    grid = [4, 8, 16, 32, 64]
    snn = {4: 90.0, 8: 96.0, 16: 97.1, 32: 97.6, 64: 97.7}
    assert mod.select_T(98.0, snn, grid, 1.0) == (16, True)       # 98.0 - 97.1 = 0.9
    assert mod.select_T(98.0, {T: 90.0 for T in grid}, grid, 1.0) == (64, False)
    assert mod.select_T(98.0, {T: 97.0 for T in grid}, grid, 1.0) == (4, True)  # gap exactly 1.0 qualifies


def test_mean_and_sample_std(mod):
    s = mod.mean_std([97.0, 98.0, 99.0])
    assert s["mean"] == pytest.approx(98.0) and s["std_sample"] == pytest.approx(1.0) and s["n"] == 3


def test_canonical_pins_cover_all_four_files(mod):
    assert set(mod.MNIST_FILES) == {n for pair in mod.SPLIT_FILES.values() for n in pair}
    for spec in mod.MNIST_FILES.values():
        assert len(spec["md5"]) == 32 and len(spec["sha256"]) == 64 and spec["size"] > 0


# ---------------------------------------------------------------- IDX / dataset integrity (R3)
def _idx_bytes(arr, magic=None, dims=None):
    arr = np.asarray(arr, dtype=np.uint8)
    magic = magic if magic is not None else (0x00000800 | arr.ndim)
    dims = dims if dims is not None else arr.shape
    return magic.to_bytes(4, "big") + b"".join(int(d).to_bytes(4, "big") for d in dims) + arr.tobytes()


def _pin(data_gz, magic, dims):
    return {"size": len(data_gz), "md5": hashlib.md5(data_gz).hexdigest(),
            "sha256": hashlib.sha256(data_gz).hexdigest(), "magic": magic, "dims": tuple(dims)}


def test_parse_idx_rejects_malformed_files(mod):
    spec_img = {"magic": 0x00000803, "dims": (2, 28, 28)}
    spec_lab = {"magic": 0x00000801, "dims": (2,)}
    good = np.zeros((2, 28, 28), np.uint8)
    assert mod.parse_idx(_idx_bytes(good), spec_img, "x").shape == (2, 28, 28)
    with pytest.raises(ValueError, match="magic"):
        mod.parse_idx(_idx_bytes(good, magic=0x00000903), spec_img, "x")      # wrong type byte
    with pytest.raises(ValueError, match="magic"):
        mod.parse_idx(_idx_bytes([1, 2]), spec_img, "x")                       # labels file as images
    with pytest.raises(ValueError, match="dimensions"):
        mod.parse_idx(_idx_bytes(np.zeros((3, 28, 28))), spec_img, "x")        # wrong sample count
    with pytest.raises(ValueError, match="payload"):
        mod.parse_idx(_idx_bytes(good)[:-1], spec_img, "x")                    # truncated
    with pytest.raises(ValueError, match="payload"):
        mod.parse_idx(_idx_bytes(good) + b"\0", spec_img, "x")                 # trailing bytes
    with pytest.raises(ValueError, match="label value"):
        mod.parse_idx(_idx_bytes([3, 10]), spec_lab, "x")                      # label outside 0..9
    with pytest.raises(ValueError, match="truncated"):
        mod.parse_idx(b"\0\0", spec_lab, "x")


def test_real_pins_reject_non_canonical_content(mod, tmp_path):
    for name in mod.SPLIT_FILES["train"]:
        (tmp_path / name).write_bytes(gzip.compress(_idx_bytes([1, 2, 3]), mtime=0))
    with pytest.raises(ValueError, match="does not match the canonical value"):
        mod.load_mnist(tmp_path, "train")


def test_uncompressed_idx_files_are_not_accepted(mod, tmp_path):
    for name in mod.SPLIT_FILES["train"]:
        (tmp_path / name[:-3]).write_bytes(_idx_bytes([1, 2, 3]))  # no .gz: bypass attempt
    with pytest.raises(FileNotFoundError, match="canonical compressed"):
        mod.load_mnist(tmp_path, "train")


def test_hash_checks_cover_size_md5_and_sha256(mod, tmp_path, monkeypatch):
    lab = gzip.compress(_idx_bytes(np.array([1, 2, 3])), mtime=0)
    img = gzip.compress(_idx_bytes(np.zeros((3, 28, 28))), mtime=0)
    pins = {"train-images-idx3-ubyte.gz": _pin(img, 0x00000803, (3, 28, 28)),
            "train-labels-idx1-ubyte.gz": _pin(lab, 0x00000801, (3,))}
    monkeypatch.setattr(mod, "MNIST_FILES", pins)
    (tmp_path / "train-images-idx3-ubyte.gz").write_bytes(img)
    (tmp_path / "train-labels-idx1-ubyte.gz").write_bytes(lab)
    raw = mod.load_mnist(tmp_path, "train")
    assert raw.targets.tolist() == [1, 2, 3] and raw.files["labels"]["verified"] is True
    for key, bad in (("size", 1), ("md5", "0" * 32), ("sha256", "0" * 64)):
        broken = copy.deepcopy(pins)
        broken["train-labels-idx1-ubyte.gz"][key] = bad
        monkeypatch.setattr(mod, "MNIST_FILES", broken)
        with pytest.raises(ValueError, match=key):
            mod.load_mnist(tmp_path, "train")


def test_test_split_is_locked_without_preflight_approval(mod, tmp_path):
    with pytest.raises(mod.TestSetLocked):
        mod.load_mnist(tmp_path / "does-not-exist", "test")  # refused before any file access
    with pytest.raises(mod.TestSetLocked):
        mod.load_mnist(tmp_path, "test", approval=object())
    with pytest.raises(mod.TestSetLocked):
        mod._Approval(object(), tmp_path)  # cannot be forged without the private key


# ---------------------------------------------------------------- reference gate (R2), unit level
TINY = {"seeds": [0, 1], "T_grid": [2, 4], "encoding": "rate", "reference_encoding": "analog",
        "reference_samples": 16, "hidden_units": 100}


def _good_checks(cfg=TINY):
    n, h = cfg["reference_samples"], cfg["hidden_units"]
    return {str(s): [{"T": T, "encoding": enc, "n_samples": n, "n_if_layers_torch": 1, "n_if_layers_reference": 1,
                      "spike_shapes_torch": [[T, n, h]], "spike_shapes_reference": [[T, n, h]],
                      "spike_mismatches_float64": 0, "spike_elements": T * n * h, "total_spikes_reference": 5,
                      "outputs_finite": True, "max_abs_output_diff_float64": 0.0,
                      "prediction_agreement_float32_vs_reference": 1.0}
                     for enc in ("rate", "analog") for T in cfg["T_grid"]] for s in cfg["seeds"]}


@pytest.mark.parametrize("mutate,expect", [
    (lambda c: c["0"][0].update(spike_mismatches_float64=1), "spike mismatches = 1"),
    (lambda c: c["0"][0].update(spike_mismatches_float64=None), "spike mismatches = None"),
    (lambda c: c["0"][0].update(outputs_finite=False), "non-finite"),
    (lambda c: c["0"][0].update(max_abs_output_diff_float64=1e-8), "exceeds"),
    (lambda c: c["0"][0].update(max_abs_output_diff_float64=float("nan")), "exceeds"),
    (lambda c: c["0"][0].update(n_samples=15), "n_samples"),
    (lambda c: c["0"][0].update(n_if_layers_reference=2), "IF layer count"),
    (lambda c: c["0"][0].update(spike_shapes_reference=[[2, 16, 100], [2, 16, 100]]), "spike shapes"),
    (lambda c: c["0"][0].update(spike_elements=1), "spike_elements"),
    (lambda c: c["1"].pop(), "expected exactly"),                       # a (T, encoding) check missing
    (lambda c: c["1"].append(dict(c["1"][0])), "expected exactly"),     # duplicate check
    (lambda c: c.pop("1"), "expected ['0', '1']"),                      # a seed missing
])
def test_reference_gate_rejects(mod, mutate, expect):
    checks = _good_checks()
    assert mod.reference_gate(checks, TINY) == []
    mutate(checks)
    failures = mod.reference_gate(checks, TINY)
    assert failures and any(expect in f for f in failures), failures


def test_float32_agreement_is_a_diagnostic_not_a_gate(mod):
    checks = _good_checks()
    checks["0"][0]["prediction_agreement_float32_vs_reference"] = 0.5
    assert mod.reference_gate(checks, TINY) == []


def test_reference_check_does_not_truncate_on_layer_count_mismatch(mod, monkeypatch):
    import torch
    real = mod.simulate_if_network

    def extra_layer(*a, **k):
        r = real(*a, **k)
        r["spikes"] = list(r["spikes"]) + [r["spikes"][0]]
        return r

    monkeypatch.setattr(mod, "simulate_if_network", extra_layer)
    snn = mod.make_snn_shell()
    chk = mod.reference_check(snn, torch.rand(4, 784), 2, "rate")
    assert chk["n_if_layers_torch"] == 1 and chk["n_if_layers_reference"] == 2
    assert chk["spike_mismatches_float64"] is None  # not silently compared on the common prefix


# ---------------------------------------------------------------- synthetic canonical world
def _world_protocol(mod):
    p = copy.deepcopy(mod.PROTOCOL)
    p.update({"seeds": [0, 1], "n_train": 200, "n_val": 40, "n_test": 60, "ann_epochs": 1, "qcfs_epochs": 1,
              "if_epochs": 1, "T_finetune": 4, "T_grid": [2, 4], "T_diagnostic": [8], "reference_samples": 16,
              "batch_size": 64})
    return p


@pytest.fixture(scope="module")
def world(mod, tmp_path_factory):
    base = tmp_path_factory.mktemp("c7world")
    data = base / "data"
    data.mkdir()
    raw = mod.synthetic_mnist(300, seed=7)
    imgs, labs = raw.data.numpy(), raw.targets.numpy().astype(np.uint8)
    parts = {"train": (imgs[:240], labs[:240]), "test": (imgs[240:], labs[240:])}
    pins = {}
    for split, (x, y) in parts.items():
        img_name, lab_name = mod.SPLIT_FILES[split]
        for name, arr, magic in ((img_name, x, 0x00000803), (lab_name, y, 0x00000801)):
            gz = gzip.compress(_idx_bytes(arr), mtime=0)
            (data / name).write_bytes(gz)
            pins[name] = _pin(gz, magic, arr.shape)
    doc = base / "PROTOCOL.md"
    doc.write_text("synthetic C7 protocol document\n")
    w = {"base": base, "data": data, "pins": pins, "protocol": _world_protocol(mod), "doc": doc,
         "doc_sha": hashlib.sha256(doc.read_bytes()).hexdigest()}
    with pytest.MonkeyPatch.context() as mp:
        reads = _patch_world(mod, mp, w)
        mod.main(["develop", "--data-dir", str(data), "--out-dir", str(base / "run"), "--quiet"])
        w["develop_reads"] = list(reads)
    w["run"] = base / "run"
    return w


def _patch_world(mod, mp, w, clean=True, head=FAKE_COMMIT):
    mp.setattr(mod, "MNIST_FILES", w["pins"])
    mp.setattr(mod, "PROTOCOL", copy.deepcopy(w["protocol"]))
    mp.setattr(mod, "PROTOCOL_DOC", w["doc"])
    mp.setattr(mod, "git_head", lambda: head)
    mp.setattr(mod, "git_clean", lambda: clean)
    mp.setattr(mod, "provenance",
               lambda extra=None: {**nc_evaluation.provenance(extra), "git_commit": FAKE_COMMIT, "git_dirty": False})
    reads = []
    real_read = mod.read_verified_idx

    def spy(path):
        reads.append(Path(path).name)
        return real_read(path)

    mp.setattr(mod, "read_verified_idx", spy)
    return reads


def _evaluate(mod, w, run_dir, out_dir, data_dir=None, doc_sha=None, commit=FAKE_COMMIT):
    return mod.main(["evaluate-test", "--run-dir", str(run_dir), "--data-dir", str(data_dir or w["data"]),
                     "--out-dir", str(out_dir), "--protocol-sha256", doc_sha or w["doc_sha"],
                     "--approved-commit", commit, "--quiet"])


def _copy_run(w, tmp_path):
    dst = tmp_path / "run"
    shutil.copytree(w["run"], dst)
    return dst


def test_develop_never_reads_test_files(world):
    """Test files sit in the data directory, yet develop reads only the training files."""
    assert sorted(set(world["develop_reads"])) == ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"]
    rec = json.loads((world["run"] / "run.json").read_text())
    assert rec["data"]["test_set_loaded"] is False and rec["mode"] == "mnist" and rec["protocol_conformant"]
    assert rec["reference_gate"]["pass"] is True and rec["reference_gate"]["failures"] == []
    for s in ("0", "1"):
        for kind in ("ann", "snn"):
            meta = rec["checkpoints"][s][kind]
            assert hashlib.sha256((world["run"] / meta["file"]).read_bytes()).hexdigest() == meta["sha256"]
        chk = rec["seeds"][s]["reference_check"]
        assert len(chk) == 4 and all(c["spike_mismatches_float64"] == 0 for c in chk)
    assert rec["provenance"]["device"] == "cpu"


def test_develop_refuses_existing_output_directory(mod, world, tmp_path, monkeypatch):
    _patch_world(mod, monkeypatch, world)
    (tmp_path / "exists").mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        mod.main(["develop", "--data-dir", str(world["data"]), "--out-dir", str(tmp_path / "exists"), "--quiet"])


def test_positive_control_official_path_runs_once(mod, world, tmp_path, monkeypatch):
    """All gates pass on the synthetic canonical world: the test files are read
    after the preflight, results are recorded, and a second attempt is refused."""
    reads = _patch_world(mod, monkeypatch, world)
    run = _copy_run(world, tmp_path)
    att = _evaluate(mod, world, run, tmp_path / "attempt1")
    assert att["status"] == "completed" and att["test_set_loaded"] is True
    saved = json.loads((tmp_path / "attempt1" / "attempt.json").read_text())
    assert saved["status"] == "completed" and saved["test"]["n_images"] == 60
    assert saved["test"]["T_star"] in (2, 4) and saved["test"]["ann"]["n"] == 2
    assert set(saved["test"]["gate"]) == {"ann_mean_ok", "gap_ok", "T_ok", "pass"}
    assert reads.index("t10k-images-idx3-ubyte.gz") > reads.index("train-labels-idx1-ubyte.gz")
    marker = json.loads((run / mod.ATTEMPT_MARKER).read_text())
    assert marker["status"] == "completed"
    reads.clear()
    with pytest.raises(SystemExit, match="refused"):
        _evaluate(mod, world, run, tmp_path / "attempt2")
    second = json.loads((tmp_path / "attempt2" / "attempt.json").read_text())
    assert second["status"] == "refused" and any("already attempted" in f for f in second["failures"])
    assert not any(r.startswith("t10k") for r in reads)


def _edit_json(path, fn):
    rec = json.loads(path.read_text())
    fn(rec)
    path.write_text(json.dumps(rec))


def _corrupt_checkpoint(run):
    with open(run / "snn_seed1.pt", "ab") as fh:
        fh.write(b"\0")


def _drop_check(rec):
    rec["seeds"]["0"]["reference_check"].pop()


NEGATIVE = {
    "tampered_checkpoint": (lambda run: _corrupt_checkpoint(run), {}, "SHA-256 does not match"),
    "missing_reference_check": (lambda run: _edit_json(run / "run.json", _drop_check), {},
                                "expected exactly"),
    "recorded_mismatch": (lambda run: _edit_json(
        run / "run.json", lambda r: r["seeds"]["1"]["reference_check"][0].update(spike_mismatches_float64=3)),
        {}, "spike mismatches = 3"),
    "wrong_protocol_sha": (None, {"doc_sha": "0" * 64}, "protocol document"),
    "wrong_commit": (None, {"commit": "d" * 40}, "approved commit"),
    "dirty_tree": (None, {"clean": False}, "not clean"),
    "nonconformant": (lambda run: _edit_json(run / "run.json", lambda r: r.update(
        protocol_conformant=False, overrides={"ann_epochs": 2})), {}, "not protocol-conformant"),
    "protocol_changed": (lambda run: _edit_json(run / "run.json", lambda r: r["protocol"].update(T_grid=[2])),
                         {}, "differs from the current PROTOCOL"),
    "synthetic_run": (lambda run: _edit_json(run / "run.json", lambda r: r.update(mode="synthetic-smoke")), {},
                      "expected develop/mnist"),
    "gpu_run": (lambda run: _edit_json(run / "run.json", lambda r: r["provenance"].update(device="cuda")), {},
                "requires 'cpu'"),
    "validation_not_reproduced": (lambda run: _edit_json(
        run / "run.json", lambda r: r["seeds"]["0"].update(ann_val_accuracy=12.5)), {}, "ANN validation"),
    "selection_tampered": (lambda run: _edit_json(
        run / "run.json", lambda r: r["selection"].update(T_star=99)), {}, "recomputed selection"),
}


@pytest.mark.parametrize("case", sorted(NEGATIVE))
def test_negative_control_gate_failure_blocks_test_access(mod, world, tmp_path, monkeypatch, case):
    mutate, opts, expect = NEGATIVE[case]
    reads = _patch_world(mod, monkeypatch, world, clean=opts.get("clean", True))
    run = _copy_run(world, tmp_path)
    if mutate:
        mutate(run)
    with pytest.raises(SystemExit, match="refused"):
        _evaluate(mod, world, run, tmp_path / "attempt", doc_sha=opts.get("doc_sha"),
                  commit=opts.get("commit", FAKE_COMMIT))
    att = json.loads((tmp_path / "attempt" / "attempt.json").read_text())
    assert att["status"] == "refused" and att["test_set_loaded"] is False
    assert any(expect in f for f in att["failures"]), att["failures"]
    assert not any(r.startswith("t10k") for r in reads), reads
    assert not (run / mod.ATTEMPT_MARKER).exists()


def test_negative_control_tampered_training_file(mod, world, tmp_path, monkeypatch):
    reads = _patch_world(mod, monkeypatch, world)
    run = _copy_run(world, tmp_path)
    data = tmp_path / "data"
    shutil.copytree(world["data"], data)
    blob = bytearray((data / "train-labels-idx1-ubyte.gz").read_bytes())
    blob[-9] ^= 0xFF
    (data / "train-labels-idx1-ubyte.gz").write_bytes(bytes(blob))
    with pytest.raises(SystemExit, match="refused"):
        _evaluate(mod, world, run, tmp_path / "attempt", data_dir=data)
    att = json.loads((tmp_path / "attempt" / "attempt.json").read_text())
    assert any("training files" in f for f in att["failures"])
    assert not any(r.startswith("t10k") for r in reads)


@pytest.mark.parametrize("fault", ["spike_flip", "nan_output", "extra_layer"])
def test_negative_control_reference_failure_in_develop_blocks_test_access(mod, world, tmp_path, monkeypatch, fault):
    """A reference failure during develop is recorded as a failed gate, and the
    official evaluation of that run is refused without reading test files."""
    reads = _patch_world(mod, monkeypatch, world)
    real = mod.simulate_if_network

    def faulty(*a, **k):
        r = real(*a, **k)
        if fault == "spike_flip":
            r["spikes"][0][0, 0, 0] = ~r["spikes"][0][0, 0, 0]
        elif fault == "nan_output":
            r["output"] = r["output"].copy()
            r["output"][0, 0] = np.nan
        else:
            r["spikes"] = list(r["spikes"]) + [r["spikes"][0]]
        return r

    monkeypatch.setattr(mod, "simulate_if_network", faulty)
    rec = mod.main(["develop", "--data-dir", str(world["data"]), "--out-dir", str(tmp_path / "run"), "--quiet"])
    assert rec["reference_gate"]["pass"] is False and rec["reference_gate"]["failures"]
    reads.clear()
    with pytest.raises(SystemExit, match="refused"):
        _evaluate(mod, world, tmp_path / "run", tmp_path / "attempt")
    att = json.loads((tmp_path / "attempt" / "attempt.json").read_text())
    assert any("reference" in f for f in att["failures"])
    assert not any(r.startswith("t10k") for r in reads)


def test_evaluate_refuses_existing_output_directory(mod, world, tmp_path, monkeypatch):
    reads = _patch_world(mod, monkeypatch, world)
    run = _copy_run(world, tmp_path)
    (tmp_path / "attempt").mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        _evaluate(mod, world, run, tmp_path / "attempt")
    assert reads == [] and not (run / mod.ATTEMPT_MARKER).exists()


def test_synthetic_smoke_mode_is_not_conformant(mod, tmp_path):
    rec = mod.main(["develop", "--synthetic", "240", "--out-dir", str(tmp_path / "run"), "--ann-epochs", "1",
                    "--qcfs-epochs", "1", "--if-epochs", "1", "--seeds", "0", "1", "--reference-samples", "16",
                    "--quiet"])
    assert rec["protocol_conformant"] is False and rec["mode"] == "synthetic-smoke"
    assert rec["data"]["test_set_loaded"] is False
    sp = rec["data"]["split"]
    assert sp["n_train"] + sp["n_val"] == 240 and sp["n_val"] == 20
    for s in ("0", "1"):
        assert set(rec["seeds"][s]["snn_val_accuracy"]["rate"]) == {"4", "8", "16", "32", "64", "128"}
    assert rec["selection"]["T_star"] in (4, 8, 16, 32, 64)
