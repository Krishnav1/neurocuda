"""
C1 — explicit temporal execution (neurocuda.temporal) and the NumPy reference.

Checks exact executed step counts, spike traces, state reset between calls,
sample independence, the deterministic rate code, temporal input, and the
spike-for-spike agreement between the PyTorch path and neurocuda.reference.
"""
import math

import numpy as np
import pytest
import snntorch as snn
import torch
import torch.nn as nn

from neurocuda.backends import get_backend
from neurocuda.models import IFNeuron
from neurocuda.reference import simulate_if_network
from neurocuda.temporal import execution_kind, rate_spikes, run_snn


class IFMLP(nn.Module):
    def __init__(self, sizes=(12, 10, 8, 3), thetas=(0.7, 1.3), bias=False):
        super().__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=bias))
            if i < len(sizes) - 2:
                layers.append(IFNeuron(thresh=thetas[i]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class IFConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.if1 = IFNeuron(thresh=0.5)
        self.fc = nn.Linear(4 * 8 * 8, 3)

    def forward(self, x):
        return self.fc(torch.flatten(self.if1(self.conv(x)), 1))


def _count_calls(module):
    calls = {"n": 0}
    module.register_forward_hook(lambda *a: calls.__setitem__("n", calls["n"] + 1))
    return calls


@pytest.fixture
def mlp():
    torch.manual_seed(0)
    return IFMLP().eval()


# ---------------------------------------------------------------- step counts
@pytest.mark.parametrize("T", [1, 3, 8, 17])
def test_stepwise_model_runs_exactly_T_steps(mlp, T):
    calls = _count_calls(mlp.net[1])
    res = run_snn(mlp, torch.rand(5, 12), T, record=True)
    assert calls["n"] == T and res.steps == T and res.kind == "stepwise"
    assert res.per_step.shape == (T, 5, 3)
    assert res.spikes["net.1"].shape == (T, 5, 10) and res.spikes["net.1"].dtype == torch.bool
    torch.testing.assert_close(res.output, res.per_step.mean(0))


@pytest.mark.parametrize("target", ["cpu", "gpu", "loihi"])
@pytest.mark.parametrize("shape", [(2, 1, 8, 8), (2, 256)])
def test_backends_run_T_steps_for_static_input(target, shape):
    torch.manual_seed(0)
    model = IFConv() if len(shape) == 4 else nn.Sequential(nn.Linear(256, 6), IFNeuron(0.5), nn.Linear(6, 3))
    backend = get_backend(target)
    compiled = backend.compile(model)
    neuron = [m for m in compiled.modules() if isinstance(m, IFNeuron)][0]
    calls = _count_calls(neuron)
    x = torch.rand(*shape) * 3
    backend.run(compiled, x, T=11)
    assert calls["n"] == 11  # NC-00 P3: the Loihi backend ran 4-D input for one step


# ---------------------------------------------------------------- state
def test_repeated_inference_is_identical_and_state_is_cleared(mlp):
    x = torch.rand(4, 12) * 2
    a = run_snn(mlp, x, 16).output
    b = run_snn(mlp, x, 16).output
    assert torch.equal(a, b)
    assert all(m.v is None for m in mlp.modules() if isinstance(m, IFNeuron))


def test_previous_batch_does_not_contaminate_next(mlp):
    xa, xb = torch.rand(4, 12) * 3, torch.rand(4, 12)
    alone = run_snn(mlp, xb, 16).output
    run_snn(mlp, xa, 16)
    after = run_snn(mlp, xb, 16).output
    assert torch.equal(alone, after)


def test_stale_state_from_direct_calls_is_reset(mlp):
    x = torch.rand(3, 12)
    clean = run_snn(mlp, x, 8).output
    mlp(torch.rand(3, 12) * 5)  # leave state behind
    assert torch.equal(run_snn(mlp, x, 8).output, clean)


def test_samples_in_a_batch_are_independent(mlp):
    x = torch.rand(6, 12) * 2
    batch = run_snn(mlp, x, 12, record=True)
    for i in range(6):
        single = run_snn(mlp, x[i:i + 1], 12, record=True)
        torch.testing.assert_close(single.output[0], batch.output[i], rtol=0, atol=1e-6)
        assert torch.equal(single.spikes["net.1"][:, 0], batch.spikes["net.1"][:, i])


# ---------------------------------------------------------------- neuron maths
def test_single_if_neuron_spike_count_matches_closed_form():
    # Assumptions (temporal docstring): eval mode, constant analog input 0 <= I <= theta,
    # v0 = theta/2, exact arithmetic (dyadic values in float64).
    theta = 1.0
    neuron = nn.Sequential(IFNeuron(thresh=theta)).double().eval()
    currents = torch.tensor([0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.8125, 1.0], dtype=torch.float64)
    for T in (1, 2, 5, 8, 16, 33):
        res = run_snn(neuron, currents.view(-1, 1), T, record=True)
        counts = res.spikes["0"].sum(0).view(-1)
        expected = torch.floor(T * currents / theta + 0.5)
        assert torch.equal(counts.double(), expected), (T, counts, expected)
        assert (theta * counts.double() / T - currents).abs().max() <= theta / (2 * T) + 1e-12


def test_if_output_is_graded_spike():
    neuron = nn.Sequential(IFNeuron(thresh=0.75)).eval()
    res = run_snn(neuron, torch.full((1, 1), 0.75), 4, record=True)
    assert set(res.per_step.unique().tolist()) <= {0.0, 0.75}


# ---------------------------------------------------------------- rate code
def test_rate_code_counts_and_positions():
    p = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.74, 1.0])
    for T in (1, 4, 10, 32, 64):
        s = torch.stack([rate_spikes(p, t) for t in range(T)])
        assert set(s.unique().tolist()) <= {0.0, 1.0}
        expected = torch.floor(T * p.double() + 0.5)
        assert torch.equal(s.sum(0).double(), expected)
    s = torch.stack([rate_spikes(torch.tensor([0.5]), t) for t in range(6)]).view(-1)
    assert s.tolist() == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_rate_code_rejects_out_of_range_unless_clipped():
    with pytest.raises(ValueError):
        rate_spikes(torch.tensor([-0.1, 0.5]), 0)
    with pytest.raises(ValueError):
        rate_spikes(torch.tensor([1.2]), 0)
    clipped = torch.stack([rate_spikes(torch.tensor([-0.5, 1.5]), t, clip=True) for t in range(4)])
    assert clipped.sum(0).tolist() == [0.0, 4.0]


def test_rate_encoding_presents_spikes_to_first_layer(mlp):
    x = torch.rand(3, 12)
    res = run_snn(mlp, x, 10, encoding="rate", record=True)
    assert set(res.inputs.unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(res.inputs.sum(0).double(), torch.floor(10 * x.double() + 0.5))


# ---------------------------------------------------------------- reference
def _extract(model):
    lin = [m for m in model.net if isinstance(m, nn.Linear)]
    ifs = [m for m in model.net if isinstance(m, IFNeuron)]
    return ([m.weight.detach().double().numpy() for m in lin],
            [m.thresh.double().numpy() for m in ifs],
            [None if m.bias is None else m.bias.detach().double().numpy() for m in lin])


@pytest.mark.parametrize("encoding", ["analog", "rate"])
@pytest.mark.parametrize("bias", [False, True])
def test_torch_path_matches_numpy_reference_spike_for_spike(encoding, bias):
    torch.manual_seed(3)
    model = IFMLP(sizes=(20, 16, 12, 5), thetas=(0.6, 0.9), bias=bias).double().eval()
    x = torch.rand(32, 20, dtype=torch.float64)
    T = 24
    res = run_snn(model, x, T, encoding=encoding, record=True)
    W, th, b = _extract(model)
    ref = simulate_if_network(W, th, x.numpy(), T, encoding=encoding, biases=b if bias else None)
    for name, trace in zip(["net.1", "net.3"], ref["spikes"]):
        assert np.array_equal(res.spikes[name].numpy(), trace), name
    assert res.spikes["net.1"].any() and res.spikes["net.3"].any()  # not a vacuous comparison
    np.testing.assert_allclose(res.output.numpy(), ref["output"], rtol=0, atol=1e-12)


def test_reference_counts_match_closed_form_independently():
    th = 1.0
    I = np.array([[0.0, 0.25, 0.5, 0.875, 1.0]])
    for T in (3, 8, 13):
        ref = simulate_if_network([np.eye(5), np.eye(5)], [th], I, T)
        assert np.array_equal(ref["spike_counts"][0][0], np.floor(T * I[0] / th + 0.5))


# ---------------------------------------------------------------- temporal input
def test_temporal_input_presents_frame_t_at_step_t(mlp):
    x = torch.rand(2, 7, 12)
    calls = _count_calls(mlp.net[1])
    res = run_snn(mlp, x, input_mode="temporal", record=True)
    assert calls["n"] == 7 and res.steps == 7 and res.T == 7
    assert torch.equal(res.inputs, x.transpose(0, 1))
    with pytest.raises(ValueError):
        run_snn(mlp, x, T=5, input_mode="temporal")
    with pytest.raises(ValueError):
        run_snn(mlp, x, input_mode="temporal", encoding="rate")


# ---------------------------------------------------------------- execution kinds
class SelfTimed(nn.Module):
    def __init__(self, steps=None):
        super().__init__()
        self.fc = nn.Linear(4, 2)
        self.lif = snn.Leaky(beta=0.9)
        self.steps = 3
        if steps is not None:
            self.neurocuda_timesteps = steps

    def forward(self, x):
        mem = self.lif.init_leaky()
        out = 0
        for _ in range(self.steps):
            spk, mem = self.lif(self.fc(x), mem)
            out = out + spk
        return out


def test_execution_kind_detection():
    assert execution_kind(IFMLP()) == "stepwise"
    assert execution_kind(nn.Sequential(nn.Linear(2, 2), snn.Leaky(beta=0.5, init_hidden=True))) == "stepwise"
    assert execution_kind(SelfTimed()) == "internal"
    assert execution_kind(nn.Sequential(nn.Linear(2, 2), nn.ReLU())) == "stateless"
    m = nn.Linear(2, 2)
    m.neurocuda_execution = "internal"
    assert execution_kind(m) == "internal"


def test_internal_time_model_is_called_once_and_T_is_checked():
    m = SelfTimed()
    calls = _count_calls(m)
    res = run_snn(m, torch.rand(2, 4))
    assert calls["n"] == 1 and res.steps is None and res.kind == "internal"
    with pytest.raises(ValueError, match="own time loop"):
        run_snn(m, torch.rand(2, 4), T=3)
    declared = SelfTimed(steps=3)
    assert run_snn(declared, torch.rand(2, 4), T=3).T == 3
    with pytest.raises(ValueError, match="does not match"):
        run_snn(declared, torch.rand(2, 4), T=4)


def test_snntorch_init_hidden_model_is_reset_between_calls():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(4, 6), snn.Leaky(beta=0.8, init_hidden=True), nn.Linear(6, 2)).eval()
    x = torch.rand(3, 4) * 2
    a = run_snn(m, x, 9).output
    m(torch.rand(3, 4) * 5)
    assert torch.equal(run_snn(m, x, 9).output, a)


def test_stateless_model_analog_is_single_forward():
    m = nn.Sequential(nn.Linear(4, 3), nn.ReLU())
    x = torch.rand(2, 4)
    res = run_snn(m, x, 32)
    assert res.steps == 1 and torch.equal(res.output, m(x))


def test_invalid_arguments_rejected(mlp):
    for kw in ({"T": 0}, {"T": 2.5}, {"encoding": "poisson"}, {"input_mode": "video"}):
        with pytest.raises(ValueError):
            run_snn(mlp, torch.rand(2, 12), **kw)


def test_grad_mode_backpropagates_through_time(mlp):
    mlp.train()
    x = torch.rand(4, 12) * 2
    out = run_snn(mlp, x, 6, grad=True).output
    out.sum().backward()
    g = mlp.net[0].weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert math.isfinite(out.sum().item())
