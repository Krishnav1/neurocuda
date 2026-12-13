"""
C5 — fine-tuning: BPTT within a sequence, reset/detach between batches,
straight-through gradients, configurable threshold learning rates, and
repeatable multi-epoch training. NC-00 probes: P12 (QCFSActivation had zero
input gradient) and P13 (nc.finetune crashed on the second batch).
"""
import copy

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import neurocuda as nc
from neurocuda.models import IFNeuron, QCFS, surrogate_spike
from neurocuda.qcfs import QCFSActivation
from neurocuda.temporal import run_snn


class IFMLP(nn.Module):
    def __init__(self, theta=0.5):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.if1 = IFNeuron(thresh=theta)
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc2(self.if1(self.fc1(x)))


def _task(n=96, seed=0):
    """Learnable synthetic 3-class problem."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 8, generator=g)
    y = (x[:, :3].argmax(1)).long()
    return x, y


def _loader(n=96, seed=0, shuffle=False):
    x, y = _task(n, seed)
    return DataLoader(TensorDataset(x, y), batch_size=16, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed) if shuffle else None)


def test_finetune_runs_multiple_epochs_and_updates_weights():
    # NC-00 P13: "Trying to backward through the graph a second time" on batch 2.
    torch.manual_seed(0)
    m = IFMLP()
    w0 = m.fc1.weight.detach().clone()
    out = nc.finetune(m, _loader(), epochs=3, device="cpu", lr_schedule=[1e-3], T=8)
    assert out is m and not m.training
    assert not torch.equal(w0, m.fc1.weight)
    assert all(torch.isfinite(p).all() for p in m.parameters())
    assert m.if1.v is None  # no state left behind
    assert len(m.neurocuda_finetune_history) == 3


def _manual_bptt_grad(model, x, y, T, detach_between_steps=False):
    """Hand-unrolled IF recurrence (train mode, atan surrogate), independent of run_snn."""
    model.zero_grad()
    theta = model.if1.thresh
    v = torch.ones(x.size(0), 16) * theta * 0.5
    acc = 0
    for _ in range(T):
        if detach_between_steps:
            v = v.detach()
        v = v + model.fc1(x)
        s = surrogate_spike(v, theta, model.if1.alpha)
        v = v - s * theta
        acc = acc + model.fc2(s * theta)
    nn.functional.cross_entropy(acc / T, y).backward()
    return model.fc1.weight.grad.clone()


def test_gradients_flow_through_all_timesteps():
    torch.manual_seed(1)
    m = IFMLP().train()
    x, y = _task(16)
    x = x * 2
    T = 6
    expected = _manual_bptt_grad(m, x, y, T)
    truncated = _manual_bptt_grad(m, x, y, T, detach_between_steps=True)
    m.zero_grad()
    out = run_snn(m, x, T, grad=True).output
    nn.functional.cross_entropy(out, y).backward()
    got = m.fc1.weight.grad
    assert torch.isfinite(got).all() and got.abs().sum() > 0
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-7)
    assert not torch.allclose(got, truncated, rtol=1e-3, atol=1e-6)  # membrane gradient matters


def test_state_does_not_leak_between_batches():
    torch.manual_seed(2)
    m = IFMLP().train()
    xa, ya = _task(16, seed=3)
    xb, yb = _task(16, seed=4)
    loss_b_alone = nn.functional.cross_entropy(run_snn(m, xb, 5, grad=True).output, yb)
    loss_a = nn.functional.cross_entropy(run_snn(m, xa, 5, grad=True).output, ya)
    loss_a.backward()  # batch A's graph is used and freed
    loss_b_after = nn.functional.cross_entropy(run_snn(m, xb, 5, grad=True).output, yb)
    assert torch.equal(loss_b_alone, loss_b_after)
    loss_b_after.backward()  # would raise if B's graph reached into A's freed graph


def _train_once(seed):
    torch.manual_seed(seed)
    m = IFMLP()
    nc.finetune(m, _loader(shuffle=True, seed=seed), epochs=4, device="cpu", lr_schedule=[3e-3], T=8)
    return m


def test_multi_epoch_training_is_repeatable_and_learns():
    a, b = _train_once(5), _train_once(5)
    for (ka, va), (kb, vb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert ka == kb and torch.equal(va, vb), ka
    hist = a.neurocuda_finetune_history
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert all(torch.isfinite(torch.tensor(h["train_loss"])) for h in hist)


def test_validation_selects_best_epoch():
    torch.manual_seed(0)
    m = IFMLP()
    nc.finetune(m, _loader(), epochs=3, device="cpu", lr_schedule=[1e-2], T=6, val_loader=_loader(48, seed=9))
    accs = [h["val_accuracy"] for h in m.neurocuda_finetune_history]
    assert len(accs) == 3
    ft = nc.FineTuner(m, _loader(), device="cpu", T=6)
    assert ft.evaluate(_loader(48, seed=9)) == pytest.approx(max(accs))


def test_threshold_learning_rate_is_configurable():
    class QNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1, self.act, self.fc2 = nn.Linear(8, 16), QCFS(L=4, thresh_init=1.0), nn.Linear(16, 3)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    torch.manual_seed(0)
    frozen, learned = QNet(), QNet()
    learned.load_state_dict(frozen.state_dict())
    lam0 = frozen.act.thresh.detach().clone()
    nc.finetune(frozen, _loader(), epochs=2, device="cpu", lr_schedule=[1e-3], threshold_lr=0.0)
    nc.finetune(learned, _loader(), epochs=2, device="cpu", lr_schedule=[1e-3], threshold_lr=5e-2)
    assert torch.equal(frozen.act.thresh, lam0)
    assert not torch.equal(learned.act.thresh, lam0)


def test_convert_qcfs_lambda_learns_and_lr_is_configurable():
    # CLAUDE.md known bug: lambda frozen at its initial value. Check lambda receives
    # gradient and moves, and that qcfs_lambda_lr=0 freezes it.
    torch.manual_seed(0)
    ann = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    kw = dict(qcfs_epochs=2, if_epochs=0, device="cpu", verbose=False, channel_wise=False, T=4)
    _, moved = nc.convert(copy.deepcopy(ann), _loader(), **kw)
    _, frozen = nc.convert(copy.deepcopy(ann), _loader(), qcfs_lambda_lr=0.0, **kw)
    init = 2.0 + 1e-4  # thresh_init 2.0, effective threshold |lambda| + 1e-4
    assert frozen["thresholds"][0] == pytest.approx(init, abs=1e-6)
    assert abs(moved["thresholds"][0] - init) > 1e-3
    assert moved["learning_rates"] == {"qcfs": 1e-3, "qcfs_lambda": 5e-2, "if": 3e-3}


def test_qcfs_activation_has_straight_through_gradient():
    # NC-00 P12: 0/100 inputs received a gradient.
    q = QCFSActivation(lambda_init=1.0, L=8)
    x = torch.linspace(-0.5, 1.5, 101, requires_grad=True)
    q(x).sum().backward()
    # Values that quantise to level 0 (x < 0.5/L) or saturate sit at or beyond the
    # clamp bounds, where torch.clamp gives zero gradient; in between, the STE
    # passes the gradient through the floor.
    xd = x.detach()
    inside = (xd > 0.5 / 8) & (xd < 1.0 - 0.5 / 8)
    assert inside.sum() > 40 and (x.grad[inside] != 0).all()
    assert (x.grad[xd < 0] == 0).all() and (x.grad[xd > 1.0 + 0.5 / 8] == 0).all()
    assert torch.isfinite(q.lambda_param.grad)
    # forward values unchanged by the STE: lambda * clip(floor(xL/lambda + 0.5)/L, 0, 1)
    expected = torch.clamp(torch.floor(x.detach() * 8 + 0.5) / 8, 0, 1)
    torch.testing.assert_close(q(x).detach(), expected)
