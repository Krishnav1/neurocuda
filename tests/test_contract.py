"""
C3 conversion correctness and C4 supported-operation contract.

NC-00 probes covered here: P5 (thresholds by iteration order), P6 (shared
activation), P7 (functional activations / MaxPool silently passed through).
"""
import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import neurocuda as nc
from neurocuda.contract import (UnsupportedOperationError, assert_structure_preserved,
                                check_convertible, check_target_profile)
from neurocuda.converter import _transfer_qcfs_to_if
from neurocuda.models import QCFS, IFNeuron
from neurocuda.temporal import run_snn


def _loader(shape, n=16, classes=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.rand(n, *shape, generator=g), torch.randint(0, classes, (n,), generator=g)),
                      batch_size=8)


def _convert(model, shape, **kw):
    kw = {"qcfs_epochs": 1, "if_epochs": 1, "device": "cpu", "verbose": False, "T": 4, **kw}
    return nc.convert(model, _loader(shape), **kw)


# ---------------------------------------------------------------- C3 thresholds
class Nest(nn.Module):
    def __init__(self, per_channel=False):
        super().__init__()
        nch = 4 if per_channel else None
        self.feat = nn.Sequential(nn.Linear(4, 4), QCFS(thresh_init=1.0, num_channels=nch))
        self.top = QCFS(thresh_init=9.0, num_channels=nch)
        self.out = nn.Linear(4, 2)

    def forward(self, x):
        return self.out(self.top(self.feat(x)))


@pytest.mark.parametrize("per_channel", [False, True])
def test_thresholds_follow_layer_identity(per_channel):
    # NC-00 P5: feat.1 received 9.0 and top received 1.0.
    n = Nest(per_channel)
    if per_channel:
        with torch.no_grad():
            n.feat[1].thresh.copy_(torch.tensor([1.0, 1.5, 2.0, 2.5]))
    expected = {name: m.effective_threshold().clone() for name, m in n.named_modules() if isinstance(m, QCFS)}
    legacy_order = [m.thresh.abs().item() if m.thresh.numel() == 1 else m.thresh.abs().tolist()
                    for m in n.modules() if isinstance(m, QCFS)]
    mapping = _transfer_qcfs_to_if(n, legacy_order, per_channel)  # legacy args are ignored
    assert isinstance(n.feat[1], IFNeuron) and isinstance(n.top, IFNeuron)
    torch.testing.assert_close(n.feat[1].thresh, expected["feat.1"].view_as(n.feat[1].thresh))
    torch.testing.assert_close(n.top.thresh, expected["top"].view_as(n.top.thresh))
    assert set(mapping) == {"feat.1", "top"}


def test_convert_reports_thresholds_by_layer_name():
    model = nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Sequential(nn.Linear(5, 5), nn.ReLU()), nn.Linear(5, 3))
    snn, stats = _convert(model, (6,), channel_wise=False)
    assert set(stats["thresholds_by_layer"]) == {"1", "2.1"}
    for name, thr in stats["thresholds_by_layer"].items():
        assert snn.get_submodule(name).thresh.item() == pytest.approx(thr, rel=0, abs=1e-6)


def test_qcfs_layer_and_its_if_replacement_agree_exactly_at_T_equals_L():
    # Assumptions: one QCFS layer, constant analogue input, IF v0 = theta/2,
    # IF threshold = QCFS effective threshold, T = L, eval mode, float64.
    # Then IF spike count = floor(T*z/theta + 1/2) clipped to [0, T], i.e. the
    # QCFS quantisation, and the linear read-out of the time average equals the
    # QCFS network output.
    torch.manual_seed(7)
    L = 8
    for per_channel in (None, 5):
        qcfs_net = nn.Sequential(nn.Linear(6, 5), QCFS(L=L, thresh_init=1.3, num_channels=per_channel),
                                 nn.Linear(5, 3)).double().eval()
        if per_channel:
            with torch.no_grad():
                qcfs_net[1].thresh.copy_(torch.tensor([0.7, 1.1, 1.3, 2.0, 0.9], dtype=torch.float64))
        x = (torch.rand(64, 6, dtype=torch.float64) - 0.3) * 3
        snn = copy.deepcopy(qcfs_net)
        _transfer_qcfs_to_if(snn)
        snn = snn.double().eval()
        expected = qcfs_net(x)
        got = run_snn(snn, x, T=L).output
        torch.testing.assert_close(got, expected, rtol=0, atol=1e-10)
        # The test is not vacuous: pre-activations cover below 0, inside, and above theta.
        z = qcfs_net[0](x)
        theta = qcfs_net[1].effective_threshold()
        assert (z < 0).any() and ((z > 0) & (z < theta)).any() and (z > theta).any()


def test_conversion_preserves_weight_layers_and_folds_bn():
    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = nn.Conv2d(1, 4, 3, padding=1)
            self.b1 = nn.BatchNorm2d(4)
            self.a1 = nn.ReLU()
            self.pool = nn.AvgPool2d(2)
            self.flat = nn.Flatten()
            self.fc = nn.Linear(4 * 4 * 4, 3)

        def forward(self, x):
            return self.fc(self.flat(self.pool(self.a1(self.b1(self.c1(x))))))

    ann = CNN()
    snn, _ = _convert(ann, (1, 8, 8), channel_wise=True)
    assert isinstance(snn.b1, nn.Identity) and isinstance(snn.a1, IFNeuron)
    assert snn.a1.thresh.shape == (4,)
    assert snn.c1.weight.shape == ann.c1.weight.shape and snn.fc.weight.shape == ann.fc.weight.shape
    assert_structure_preserved(ann, snn)


def test_structure_check_detects_lost_layer_and_bias():
    ann = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    snn = nn.Sequential(nn.Linear(4, 4), IFNeuron(1.0))
    with pytest.raises(AssertionError, match="missing"):
        assert_structure_preserved(ann, snn)
    snn = nn.Sequential(nn.Linear(4, 4, bias=False), IFNeuron(1.0), nn.Linear(4, 2))
    with pytest.raises(AssertionError, match="bias"):
        assert_structure_preserved(ann, snn)
    snn = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    with pytest.raises(AssertionError, match="not converted"):
        assert_structure_preserved(ann, snn)


# ---------------------------------------------------------------- C4 rejections
class SharedReLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.out = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.out(self.relu(self.l2(self.relu(self.l1(x)))))


class TwiceRegistered(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1, self.l2, self.out = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 2)
        self.a = nn.ReLU()
        self.b = self.a

    def forward(self, x):
        return self.out(self.b(self.l2(self.a(self.l1(x)))))


def _functional(fn):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1, self.act, self.out = nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2)

        def forward(self, x):
            return self.out(fn(self.act(self.l1(x))))
    return M()


def test_shared_activation_is_rejected():
    with pytest.raises(UnsupportedOperationError, match=r"'relu' is called at 2 sites"):
        _convert(SharedReLU(), (4,))


def test_twice_registered_activation_is_rejected():
    with pytest.raises(UnsupportedOperationError, match="registered twice|called at 2 sites"):
        _convert(TwiceRegistered(), (4,))


@pytest.mark.parametrize("fn,label", [
    (torch.relu, "relu"), (F.relu, "relu"), (lambda x: x.relu(), "relu"),
    (torch.sigmoid, "sigmoid"), (lambda x: torch.clamp(x, min=0), "clamp"),
    (F.gelu, "gelu"), (lambda x: F.leaky_relu(x, 0.1), "leaky_relu"),
])
def test_functional_activation_is_rejected(fn, label):
    with pytest.raises(UnsupportedOperationError, match=f"functional call .*{label}"):
        _convert(_functional(fn), (4,))


def test_functional_relu_only_model_is_rejected():
    # NC-00 P7: this "converted" to a network with no spiking neuron at all.
    class Func(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1, self.out = nn.Linear(4, 4), nn.Linear(4, 2)

        def forward(self, x):
            return self.out(torch.relu(self.l1(x)))

    with pytest.raises(UnsupportedOperationError) as e:
        _convert(Func(), (4,))
    assert "functional call" in str(e.value) and "no nn.ReLU" in str(e.value)


def test_functional_maxpool_is_rejected():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c, self.r, self.fc = nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.Linear(2 * 4 * 4, 2)

        def forward(self, x):
            return self.fc(torch.flatten(F.max_pool2d(self.r(self.c(x)), 2), 1))

    with pytest.raises(UnsupportedOperationError, match="max_pool2d"):
        _convert(M(), (1, 8, 8))


@pytest.mark.parametrize("module,shape", [
    (nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(2 * 3 * 3, 2)), (1, 8, 8)),
    (nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2)), (4,)),
    (nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 2)), (4,)),
    (nn.Sequential(nn.Linear(4, 4), nn.GELU(), nn.Linear(4, 2)), (4,)),
    (nn.Sequential(nn.Linear(4, 4), nn.LeakyReLU(), nn.ReLU(), nn.Linear(4, 2)), (4,)),
    (nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.LayerNorm(4), nn.Linear(4, 2)), (4,)),
])
def test_unsupported_modules_are_rejected_by_name(module, shape):
    with pytest.raises(UnsupportedOperationError, match="unsupported module"):
        _convert(module, shape)


def test_batchnorm_not_after_conv_is_rejected():
    m = nn.Sequential(nn.BatchNorm2d(1), nn.Conv2d(1, 2, 3), nn.ReLU(), nn.Flatten(), nn.Linear(2 * 6 * 6, 2))
    with pytest.raises(UnsupportedOperationError, match="cannot be folded"):
        _convert(m, (1, 8, 8))


def test_model_without_relu_is_rejected():
    with pytest.raises(UnsupportedOperationError, match="no nn.ReLU"):
        _convert(nn.Sequential(nn.Linear(4, 2)), (4,))


def test_probe_restores_training_mode_and_bn_stats():
    m = nn.Sequential(nn.Conv2d(1, 2, 3), nn.BatchNorm2d(2), nn.ReLU(), nn.Flatten(), nn.Linear(2 * 6 * 6, 2)).train()
    rm = m[1].running_mean.clone()
    check_convertible(m, torch.rand(2, 1, 8, 8) * 5)
    assert m.training and m[1].training and torch.equal(m[1].running_mean, rm)


# ---------------------------------------------------------------- compatibility
class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.b1, self.a1 = nn.Conv2d(2, 2, 3, padding=1), nn.BatchNorm2d(2), nn.ReLU()
        self.c2, self.b2, self.a2 = nn.Conv2d(2, 2, 3, padding=1), nn.BatchNorm2d(2), nn.ReLU()

    def forward(self, x):
        return self.a2(self.b2(self.c2(self.a1(self.b1(self.c1(x))))) + x)


@pytest.mark.parametrize("model,shape", [
    (nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 3)), (6,)),
    (nn.Sequential(nn.Linear(6, 5, bias=False), nn.ReLU(), nn.Dropout(0.1), nn.Linear(5, 3, bias=False)), (6,)),
    (nn.Sequential(nn.Conv2d(2, 2, 1), nn.ReLU(), Residual(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                   nn.Linear(2, 3)), (2, 6, 6)),
])
def test_supported_models_still_convert(model, shape):
    snn, stats = _convert(model, shape)
    assert any(isinstance(m, IFNeuron) for m in snn.modules())
    assert stats["contract"]["leaf_calls"]


# ---------------------------------------------------------------- spinnaker profile
def test_spinnaker_profile_accepts_bias_free_if_mlp():
    ann = nn.Sequential(nn.Linear(784, 100, bias=False), nn.ReLU(), nn.Linear(100, 10, bias=False))
    snn, _ = _convert(ann, (784,), channel_wise=False)
    check_target_profile(snn, "spinnaker")


@pytest.mark.parametrize("snn,match", [
    (nn.Sequential(nn.Linear(4, 4), IFNeuron(1.0), nn.Linear(4, 2, bias=False)), "bias"),
    (nn.Sequential(nn.Conv2d(1, 2, 3, bias=False), IFNeuron(1.0), nn.Flatten(), nn.Linear(2, 2, bias=False)),
     "not part of"),
    (nn.Sequential(nn.Linear(4, 2, bias=False)), "no IFNeuron"),
])
def test_spinnaker_profile_rejects(snn, match):
    with pytest.raises(UnsupportedOperationError, match=match):
        check_target_profile(snn, "spinnaker")
    with pytest.raises(ValueError):
        check_target_profile(snn, "loihi")
