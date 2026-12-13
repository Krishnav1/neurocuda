"""
Portable tests for neurocuda.compile() and the gpu / cpu / loihi backends.

These cover the package code that scripts/experiments/compiler_multibackend_cifar.py
exercises (list_backends, compile, backend.run, backend.benchmark, Loihi weight
quantisation, energy metadata), using a small random-weight snnTorch network and
synthetic input instead of CIFAR-10 and a trained checkpoint.

Accuracy-type criteria from that script (e.g. Loihi-vs-GPU output difference) depend
on trained weights and are checked only by tests/integration/.
"""
import copy

import pytest
import snntorch as snn
import torch
import torch.nn as nn
from snntorch import surrogate

import neurocuda as nc

T_STEPS = 4


class TinyLeakySNN(nn.Module):
    """Same structure as the experiment script's SNN (conv -> Leaky ×2 -> pool -> fc), much smaller."""

    def __init__(self, thresholds=(0.5, 0.5)):
        super().__init__()
        sg = surrogate.fast_sigmoid(slope=25)
        self.c1 = nn.Conv2d(3, 4, 3, stride=2, padding=1, bias=True)
        self.l1 = snn.Leaky(beta=1.0, threshold=thresholds[0], spike_grad=sg, reset_mechanism="subtract")
        self.c2 = nn.Conv2d(4, 8, 3, stride=2, padding=1, bias=True)
        self.l2 = snn.Leaky(beta=1.0, threshold=thresholds[1], spike_grad=sg, reset_mechanism="subtract")
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.flat = nn.Flatten()
        self.fc = nn.Linear(8, 10)

    def forward(self, x):
        m1, m2 = self.l1.init_leaky(), self.l2.init_leaky()
        out = torch.zeros(x.size(0), 10, device=x.device)
        for _ in range(T_STEPS):
            s1, m1 = self.l1(torch.relu(self.c1(x)), m1)
            s2, m2 = self.l2(torch.relu(self.c2(s1)), m2)
            out += self.fc(self.flat(self.avg(s2)))
        return out


@pytest.fixture
def tiny_snn():
    torch.manual_seed(0)
    return TinyLeakySNN()


@pytest.fixture
def x_in():
    return torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(1))


def test_list_backends_includes_core_targets():
    backends = nc.list_backends()
    for name in ("gpu", "cpu", "loihi"):
        assert name in backends
        assert isinstance(backends[name], str) and backends[name]


@pytest.mark.parametrize("target", ["gpu", "cpu", "loihi"])
def test_compile_returns_runnable_model(tiny_snn, x_in, target):
    result = nc.compile(copy.deepcopy(tiny_snn), target=target, T=T_STEPS)
    assert set(result) == {"compiled_model", "backend", "metadata"}
    assert result["metadata"]["target"] == target
    assert result["metadata"]["T"] == T_STEPS
    out = result["backend"].run(result["compiled_model"], x_in)
    assert out.shape == (4, 10)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("target", ["gpu", "cpu", "loihi"])
def test_backend_run_is_deterministic(tiny_snn, x_in, target):
    result = nc.compile(copy.deepcopy(tiny_snn), target=target, T=T_STEPS)
    a = result["backend"].run(result["compiled_model"], x_in)
    b = result["backend"].run(result["compiled_model"], x_in)
    assert torch.equal(a, b)


def test_backend_run_does_not_modify_input(tiny_snn, x_in):
    before = x_in.clone()
    result = nc.compile(copy.deepcopy(tiny_snn), target="cpu", T=T_STEPS)
    result["backend"].run(result["compiled_model"], x_in)
    assert torch.equal(x_in, before)


def test_gpu_and_cpu_backends_agree(tiny_snn, x_in):
    gpu = nc.compile(copy.deepcopy(tiny_snn), target="gpu", T=T_STEPS)
    cpu = nc.compile(copy.deepcopy(tiny_snn), target="cpu", T=T_STEPS)
    out_gpu = gpu["backend"].run(gpu["compiled_model"], x_in).cpu()
    out_cpu = cpu["backend"].run(cpu["compiled_model"], x_in)
    if gpu["backend"].device.type == "cpu":
        # Without CUDA the "gpu" backend runs on CPU: results must be identical.
        assert torch.equal(out_gpu, out_cpu)
    else:
        # The experiment script's criterion for GPU vs CPU.
        assert (out_gpu - out_cpu).abs().max().item() < 0.1


@pytest.mark.parametrize("target", ["gpu", "cpu"])
def test_benchmark_reports_latency(tiny_snn, target):
    result = nc.compile(copy.deepcopy(tiny_snn), target=target, T=T_STEPS)
    bm = result["backend"].benchmark(result["compiled_model"], input_shape=(1, 3, 32, 32), iterations=2)
    assert bm["latency_ms"] > 0


def test_loihi_compile_quantises_weights_to_8bit(tiny_snn):
    # Current behaviour: Conv2d per-output-channel scale, Linear one per-tensor scale.
    result = nc.compile(copy.deepcopy(tiny_snn), target="loihi", T=T_STEPS)
    model = result["compiled_model"]
    for conv in (model.c1, model.c2):
        w = conv.weight.detach().reshape(conv.weight.shape[0], -1)
        scale = w.abs().max(dim=1, keepdim=True)[0] / 127
        levels = w / scale.clamp(min=1e-8)
        assert torch.allclose(levels, levels.round(), atol=1e-4)
        assert levels.abs().max().item() <= 127 + 1e-4
    w = model.fc.weight.detach()
    levels = w / (w.abs().max() / 127)
    assert torch.allclose(levels, levels.round(), atol=1e-4)


def test_loihi_energy_metadata_has_expected_fields(tiny_snn):
    result = nc.compile(copy.deepcopy(tiny_snn), target="loihi", T=T_STEPS)
    energy = result["metadata"]["energy"]
    for key in ("loihi_energy_uj", "gpu_energy_uj", "energy_ratio", "total_synapses", "total_neurons"):
        assert key in energy
    assert energy["total_synapses"] > 0


@pytest.mark.xfail(
    strict=True,
    reason="Known defect NC-00 P2: LoihiBackend.compile() quantises the caller's model "
    "weights in place. Fix planned in NC-01C+D; this test must then pass.",
)
def test_loihi_compile_does_not_modify_caller_model(tiny_snn):
    before = copy.deepcopy(tiny_snn.state_dict())
    nc.compile(tiny_snn, target="loihi", T=T_STEPS)
    after = tiny_snn.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
