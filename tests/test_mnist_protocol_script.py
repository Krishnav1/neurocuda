"""
C7 preparation — smoke tests for scripts/experiments/mnist_mlp_convert.py.

Synthetic data only. No MNIST file is read and the final-test path is only
exercised for its refusal gate.
"""
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "experiments" / "mnist_mlp_convert.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("mnist_mlp_convert", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_protocol_constants_match_owner_decisions(mod):
    p = mod.PROTOCOL
    assert p["seeds"] == [0, 1, 2] and p["n_train"] == 55000 and p["n_val"] == 5000
    assert p["T_grid"] == [4, 8, 16, 32, 64] and p["T_diagnostic"] == [128]
    assert p["targets"] == {"ann_mean_accuracy_min": 97.0, "gap_mean_max_pp": 1.0, "T_max": 64}
    assert p["encoding"] == "rate" and p["reference_encoding"] == "analog"
    assert p["architecture"].startswith("784-100-10") and "bias=False" in p["architecture"]


def test_selection_rule(mod):
    grid = [4, 8, 16, 32, 64]
    snn = {4: 90.0, 8: 96.0, 16: 97.1, 32: 97.6, 64: 97.7}
    assert mod.select_T(98.0, snn, grid, 1.0) == (16, True)       # 98.0 - 97.1 = 0.9
    assert mod.select_T(98.0, {T: 90.0 for T in grid}, grid, 1.0) == (64, False)
    assert mod.select_T(98.0, {T: 97.0 for T in grid}, grid, 1.0) == (4, True)  # gap exactly 1.0 qualifies


def test_mean_and_sample_std(mod):
    s = mod.mean_std([97.0, 98.0, 99.0])
    assert s["mean"] == pytest.approx(98.0) and s["std_sample"] == pytest.approx(1.0) and s["n"] == 3


def _write_idx(path, arr, gz=False):
    arr = np.asarray(arr, dtype=np.uint8)
    header = bytes([0, 0, 8, arr.ndim]) + b"".join(int(d).to_bytes(4, "big") for d in arr.shape)
    data = header + arr.tobytes()
    path.write_bytes(gzip.compress(data) if gz else data)


def test_idx_reader_and_md5_check(mod, tmp_path):
    imgs = np.arange(3 * 28 * 28).reshape(3, 28, 28) % 256
    _write_idx(tmp_path / "train-images-idx3-ubyte", imgs)
    _write_idx(tmp_path / "train-labels-idx1-ubyte", [7, 1, 3])
    raw = mod.load_mnist(tmp_path, "train")
    assert raw.data.shape == (3, 28, 28) and raw.targets.tolist() == [7, 1, 3]
    assert np.array_equal(raw.data.numpy(), imgs.astype(np.uint8))
    with pytest.raises(FileNotFoundError):
        mod.load_mnist(tmp_path, "test")  # test files are not present and are not needed
    bad = tmp_path / "bad"
    bad.mkdir()
    _write_idx(bad / "train-images-idx3-ubyte.gz", imgs, gz=True)  # published name, wrong content
    _write_idx(bad / "train-labels-idx1-ubyte.gz", [7, 1, 3], gz=True)
    with pytest.raises(RuntimeError, match="MD5"):
        mod.load_mnist(bad, "train")


def test_test_evaluation_is_gated(mod, tmp_path):
    with pytest.raises(SystemExit):
        mod.main(["--synthetic", "120", "--out-dir", str(tmp_path), "--evaluate-test"])
    with pytest.raises(SystemExit):
        mod.main(["--synthetic", "120", "--out-dir", str(tmp_path), "--evaluate-test", "--protocol-sha256", "0" * 64])


def test_synthetic_end_to_end_smoke(mod, tmp_path):
    rec = mod.main(["--synthetic", "240", "--out-dir", str(tmp_path), "--ann-epochs", "1", "--qcfs-epochs", "1",
                    "--if-epochs", "1", "--seeds", "0", "1", "--reference-samples", "16", "--quiet"])
    saved = json.loads((tmp_path / "run.json").read_text())
    assert saved["protocol_conformant"] is False and saved["mode"] == "synthetic-smoke"
    assert saved["data"]["test_set_loaded"] is False and "test" not in saved
    sp = saved["data"]["split"]
    assert sp["n_train"] + sp["n_val"] == 240 and sp["n_val"] == 20
    for s in ("0", "1"):
        seed = saved["seeds"][s]
        assert set(seed["snn_val_accuracy"]["rate"]) == {"4", "8", "16", "32", "64", "128"}
        assert seed["conversion"]["selection"] == "validation"
        for chk in seed["reference_check"]:
            assert chk["spike_mismatches_float64"] == 0 and chk["total_spikes_reference"] > 0
        assert (tmp_path / f"snn_seed{s}.pt").exists()
    assert rec["selection"]["T_star"] in (4, 8, 16, 32, 64)
    assert saved["aggregate_validation"]["ann_val"]["n"] == 2
    assert saved["provenance"]["git_commit"] is None or len(saved["provenance"]["git_commit"]) == 40
