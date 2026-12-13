"""
C6 — scientific evaluation: partitions, dataset identity, validation-only
selection, seeds and provenance. NC-00 P4 (second half): convert() selected
checkpoints on test_loader.
"""
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

import neurocuda as nc
from neurocuda.evaluation import (assert_disjoint, dataset_fingerprint, evaluate, index_hash, provenance,
                                  set_seed, split_indices, train_val_split)
from neurocuda.models import IFNeuron


class _Indexed(Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return torch.tensor([float(i)]), i % 10


def test_mnist_sized_split_is_disjoint_complete_and_reproducible():
    tr, va = split_indices(60000, 5000, seed=0)
    assert len(tr) == 55000 and len(va) == 5000
    assert set(tr).isdisjoint(va) and set(tr) | set(va) == set(range(60000))
    tr2, va2 = split_indices(60000, 5000, seed=0)
    assert tr == tr2 and va == va2
    tr3, va3 = split_indices(60000, 5000, seed=1)
    assert va3 != va


def test_train_val_split_records_hashes():
    ds = _Indexed(100)
    tr, va, info = train_val_split(ds, 20, seed=3)
    assert len(tr) == 80 and len(va) == 20
    assert info["train_index_sha256"] == index_hash(tr.indices)
    assert info["val_index_sha256"] == index_hash(va.indices)
    assert info["split_seed"] == 3 and info["n_total"] == 100
    assert {int(tr[i][0]) for i in range(80)}.isdisjoint({int(va[i][0]) for i in range(20)})


def test_assert_disjoint_detects_overlap_and_duplicates():
    assert_disjoint([0, 1], [2, 3], [4])
    with pytest.raises(ValueError, match="both"):
        assert_disjoint([0, 1], [1, 2])
    with pytest.raises(ValueError, match="duplicates"):
        assert_disjoint([0, 0])
    with pytest.raises(ValueError):
        split_indices(10, 10, 0)


def test_dataset_fingerprint_detects_changes():
    class WithData:
        def __init__(self, data, targets):
            self.data, self.targets = data, targets

        def __len__(self):
            return len(self.targets)

    a = WithData(torch.arange(12, dtype=torch.uint8).view(3, 4), torch.tensor([0, 1, 2]))
    b = WithData(torch.arange(12, dtype=torch.uint8).view(3, 4), torch.tensor([0, 1, 1]))
    fa, fb = dataset_fingerprint(a), dataset_fingerprint(b)
    assert fa["method"] == "data+targets" and fa["n"] == 3 and fa["sha256"] != fb["sha256"]
    assert dataset_fingerprint(a) == fa
    fs = dataset_fingerprint(_Indexed(5))
    assert fs["method"] == "samples" and fs["sha256"] != dataset_fingerprint(_Indexed(6))["sha256"]


def test_convert_rejects_test_loader():
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    dl = DataLoader(TensorDataset(torch.rand(8, 4), torch.randint(0, 2, (8,))), batch_size=4)
    with pytest.raises(TypeError, match="val_loader"):
        nc.convert(model, dl, test_loader=dl, qcfs_epochs=1, if_epochs=1, device="cpu", verbose=False)


class _ReadSentinel(Dataset):
    """Counts every sample read, to prove a loader never reached selection or training."""

    def __init__(self, n=8):
        self.x, self.y = torch.rand(n, 4), torch.randint(0, 2, (n,))
        self.reads = 0

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        self.reads += 1
        return self.x[i], self.y[i]


@pytest.mark.parametrize("extra", [
    (),            # convert(model, train, test_loader)            -- old 3-argument form
    (1, 1),        # convert(model, train, test_loader, 1, 1)      -- old positional epochs
    (1, 1, "qcfs_if_ft", False, "cpu", False),  # old fully positional call
])
def test_legacy_positional_test_loader_is_rejected_before_any_data_is_read(extra):
    """R1: the old signature was convert(ann, train_loader, test_loader, ...). A third
    positional argument must be rejected, never reinterpreted as val_loader."""
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    train_ds, test_ds = _ReadSentinel(), _ReadSentinel()
    with pytest.raises(TypeError, match="exactly 2 positional arguments") as exc:
        nc.convert(model, DataLoader(train_ds, batch_size=4), DataLoader(test_ds, batch_size=4), *extra)
    assert "test_loader" in str(exc.value) and "val_loader=" in str(exc.value)
    assert test_ds.reads == 0 and train_ds.reads == 0  # nothing ran: no selection on test data
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_convert_options_are_keyword_only():
    import inspect
    params = inspect.signature(nc.convert).parameters
    assert [n for n, p in params.items() if p.kind is p.POSITIONAL_OR_KEYWORD] == ["ann_model", "train_loader"]
    assert params["val_loader"].kind is inspect.Parameter.KEYWORD_ONLY


def test_finetune_val_loader_is_keyword_only():
    import inspect
    from neurocuda.finetune import FineTuner, finetune
    for fn in (FineTuner.__init__, finetune):
        assert inspect.signature(fn).parameters["val_loader"].kind is inspect.Parameter.KEYWORD_ONLY
    snn = nn.Sequential(nn.Linear(4, 4), IFNeuron(1.0), nn.Linear(4, 2))
    dl = DataLoader(TensorDataset(torch.rand(8, 4), torch.randint(0, 2, (8,))), batch_size=4)
    with pytest.raises(TypeError):
        FineTuner(snn, dl, "cpu", 16, "analog", dl)  # val_loader cannot be passed positionally


def _convert_calls_in_repo():
    """Every call of neurocuda's convert() in repository Python files (static AST scan)."""
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    skip = {".git", ".venv", "venv", "build", "dist", "node_modules"}
    for path in sorted(root.rglob("*.py")):
        if skip & set(path.relative_to(root).parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            if (isinstance(f, ast.Name) and f.id == "convert") or (
                    isinstance(f, ast.Attribute) and f.attr == "convert"
                    and isinstance(f.value, ast.Name) and f.value.id in ("nc", "neurocuda")):
                yield path.relative_to(root), node


def test_no_repository_caller_passes_test_data_to_convert():
    """R1: no example, script, test or package module calls convert() with a third
    positional argument or test_loader=, apart from the deliberate rejection tests."""
    allowed = {"tests/test_evaluation.py"}
    calls = list(_convert_calls_in_repo())
    assert len(calls) >= 10  # the scan really finds the callers
    bad = [f"{p}:{n.lineno}" for p, n in calls if str(p) not in allowed and (
        len(n.args) > 2 or any(k.arg == "test_loader" for k in n.keywords))]
    assert bad == []


class _GradSentinel(Dataset):
    """Records whether autograd was enabled whenever a sample is read."""

    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x, self.y = torch.rand(n, 6, generator=g), torch.randint(0, 3, (n,), generator=g)
        self.grad_states = []

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        self.grad_states.append(torch.is_grad_enabled())
        return self.x[i], self.y[i]


def test_validation_data_is_only_evaluated_never_trained_on():
    torch.manual_seed(0)
    train = DataLoader(_GradSentinel(32, 1), batch_size=8)
    val_ds = _GradSentinel(16, 2)
    model = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))
    _, stats = nc.convert(model, train, val_loader=DataLoader(val_ds, batch_size=8),
                          qcfs_epochs=2, if_epochs=2, device="cpu", verbose=False, T=4)
    assert val_ds.grad_states and not any(val_ds.grad_states)  # read only under no_grad
    assert any(train.dataset.grad_states)  # training data is used with autograd
    assert stats["selection"] == "validation"
    assert stats["if_val_accuracy"] is not None and stats["qcfs_val_accuracy"] is not None


def test_without_val_loader_no_accuracy_is_reported():
    model = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))
    _, stats = nc.convert(model, DataLoader(_GradSentinel(16, 1), batch_size=8),
                          qcfs_epochs=1, if_epochs=1, device="cpu", verbose=False, T=4)
    assert stats["if_val_accuracy"] is None and stats["selection"].startswith("last epoch")


def test_evaluate_uses_T_steps_and_counts_all_samples():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(6, 5), IFNeuron(0.5), nn.Linear(5, 3))
    calls = {"n": 0}
    m[1].register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
    dl = DataLoader(TensorDataset(torch.rand(10, 6), torch.randint(0, 3, (10,))), batch_size=4)
    res = evaluate(m, dl, T=7)
    assert res["total"] == 10 and calls["n"] == 7 * 3
    assert 0 <= res["accuracy"] <= 100


def test_set_seed_reproduces_initialisation():
    set_seed(11)
    a = nn.Linear(5, 5).weight.detach().clone()
    set_seed(11)
    b = nn.Linear(5, 5).weight.detach().clone()
    assert torch.equal(a, b)


def test_provenance_has_required_fields():
    rec = provenance({"seed": 0})
    for k in ("timestamp_utc", "git_commit", "neurocuda", "python", "torch", "numpy", "platform", "seed"):
        assert k in rec
