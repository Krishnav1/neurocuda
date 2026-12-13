"""
Supported-operation contract for ANN -> SNN conversion (``neurocuda.convert``).

A model is convertible when one probe forward pass on a real input shows:

Leaf modules (modules without children) are all of:
    nn.Linear, nn.Conv2d                      weights carried over unchanged
    nn.ReLU                                   becomes QCFS, then an IFNeuron
    nn.BatchNorm2d                            only when it directly follows a
                                              Conv2d (folded into that conv)
    nn.AvgPool2d, nn.AdaptiveAvgPool2d        linear, spike-compatible
    nn.Flatten, nn.Identity, nn.Dropout       shape / identity at inference
Container modules (nn.Sequential, custom blocks) may hold these; tensor
arithmetic in their forward code (reshape, flatten, residual ``+``) is executed
by PyTorch as written.

Rejected with :class:`UnsupportedOperationError`, naming the module or call:
    * any other leaf module type (MaxPool, BatchNorm1d, LayerNorm, SiLU, GELU,
      Sigmoid, Tanh, LeakyReLU, attention, ...). NeuroCUDA no longer silently
      replaces SiLU/GELU by a ReLU-type QCFS activation;
    * an activation module called at more than one site in one forward pass
      (a shared module would become a single stateful neuron);
    * activation, max-pooling or normalisation *functions* called outside a
      module (``torch.relu``, ``F.relu``, ``x.relu()``, ``F.max_pool2d``,
      ``torch.clamp``, ``F.batch_norm``, ...): they would stay continuous;
    * a BatchNorm2d that is not applied directly to its preceding Conv2d.

Hardware profiles (:func:`check_target_profile`)
    ``"spinnaker"``: the first SpiNNaker target is a bias-free fully connected
    IF network (Linear -> IFNeuron -> ... -> Linear, ``bias=False``). This is a
    model-format check only: SpiNNaker execution is not supported or claimed
    until NC-02 demonstrates it.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List

import torch
import torch.nn as nn
from torch.overrides import TorchFunctionMode

SUPPORTED_LEAF_TYPES = (
    nn.Linear, nn.Conv2d, nn.ReLU, nn.BatchNorm2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d,
    nn.Flatten, nn.Identity, nn.Dropout,
)
ACTIVATION_TYPES = (nn.ReLU,)

_FUNCTIONAL_NAMES = {
    "relu", "relu_", "relu6", "leaky_relu", "leaky_relu_", "gelu", "silu", "elu", "selu", "celu",
    "hardtanh", "hardswish", "hardsigmoid", "mish", "softplus", "sigmoid", "sigmoid_", "tanh", "tanh_",
    "threshold", "threshold_", "clamp", "clamp_", "clip", "clip_", "clamp_min", "clamp_min_",
    "max_pool1d", "max_pool2d", "max_pool3d", "max_pool1d_with_indices", "max_pool2d_with_indices",
    "max_pool3d_with_indices", "adaptive_max_pool1d", "adaptive_max_pool2d", "adaptive_max_pool3d",
    "adaptive_max_pool1d_with_indices", "adaptive_max_pool2d_with_indices", "batch_norm", "layer_norm",
    "group_norm", "instance_norm", "softmax", "log_softmax",
}


class UnsupportedOperationError(ValueError):
    """The model uses an operation outside the conversion contract."""


def _fname(func) -> str:
    return getattr(func, "__name__", str(func))


class _FunctionalRecorder(TorchFunctionMode):
    def __init__(self, inside):
        super().__init__()
        self.inside = inside
        self.calls: List[str] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not self.inside and _fname(func) in _FUNCTIONAL_NAMES:
            mod = getattr(func, "__module__", None) or ""
            self.calls.append(f"{mod}.{_fname(func)}".strip("."))
        return func(*args, **kwargs)


def probe_model(model: nn.Module, example_input, forward=None) -> Dict:
    """Run one forward pass and record leaf-module calls and functional ops.

    ``forward(model, x)`` overrides how the model is called (default ``model(x)``).
    The model's train/eval mode is restored afterwards; the probe runs in eval
    mode under ``torch.no_grad()`` so BatchNorm statistics are not updated.
    """
    leaves = {name: m for name, m in model.named_modules() if not list(m.children())}
    inside: List[str] = []
    order: List[str] = []
    counts: Counter = Counter()
    handles = []
    for name, m in leaves.items():
        def pre(mod, inp, _n=name):
            inside.append(_n)
            order.append(_n)
            counts[_n] += 1

        def post(mod, inp, out, _n=name):
            inside.pop()
        handles.append(m.register_forward_pre_hook(pre))
        handles.append(m.register_forward_hook(post))

    modes = {m: m.training for m in model.modules()}
    recorder = _FunctionalRecorder(inside)
    try:
        model.eval()
        with torch.no_grad(), recorder:
            (forward or (lambda mdl, x: mdl(x)))(model, example_input)
    finally:
        for h in handles:
            h.remove()
        for m, mode in modes.items():
            m.training = mode
    return {"leaves": leaves, "order": order, "counts": counts, "functional": recorder.calls}


def _preceding_sibling(model, name):
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    names = [n for n, _ in parent.named_children()]
    i = names.index(child)
    if i == 0:
        return None, None
    prev = names[i - 1]
    return (f"{parent_name}.{prev}" if parent_name else prev), getattr(parent, prev)


def check_convertible(model: nn.Module, example_input, forward=None) -> Dict:
    """Raise UnsupportedOperationError unless ``model`` satisfies the contract.

    Returns the probe report (leaf call order/counts, functional calls).
    """
    report = probe_model(model, example_input, forward)
    problems = []

    for name, m in report["leaves"].items():
        if not isinstance(m, SUPPORTED_LEAF_TYPES):
            problems.append(f"unsupported module '{name}' ({type(m).__name__})")

    for name, m in report["leaves"].items():
        if isinstance(m, ACTIVATION_TYPES) and report["counts"][name] > 1:
            problems.append(f"activation module '{name}' is called at {report['counts'][name]} sites; "
                            "give every call site its own nn.ReLU")
    # The same activation object registered under two names is also shared.
    seen = {}
    for name, m in model.named_modules(remove_duplicate=False):
        if isinstance(m, ACTIVATION_TYPES) and not list(m.children()):
            if id(m) in seen and seen[id(m)] != name:
                problems.append(f"activation module registered twice ('{seen[id(m)]}' and '{name}')")
            seen.setdefault(id(m), name)

    for call in sorted(set(report["functional"])):
        problems.append(f"functional call '{call}' outside a module (use nn.ReLU / supported modules)")

    order = report["order"]
    for name, m in report["leaves"].items():
        if isinstance(m, nn.BatchNorm2d):
            prev_name, prev = _preceding_sibling(model, name)
            idx = [i for i, n in enumerate(order) if n == name]
            applied_after_conv = bool(idx) and all(i > 0 and order[i - 1] == prev_name for i in idx)
            if not isinstance(prev, nn.Conv2d) or not applied_after_conv:
                problems.append(f"BatchNorm2d '{name}' does not directly follow a Conv2d and cannot be folded")

    if not any(isinstance(m, ACTIVATION_TYPES) for m in report["leaves"].values()):
        problems.append("no nn.ReLU activation modules found: nothing to convert to spiking neurons")

    if problems:
        raise UnsupportedOperationError(
            "model is outside the NeuroCUDA conversion contract:\n  - " + "\n  - ".join(problems))
    return report


def assert_structure_preserved(ann: nn.Module, snn: nn.Module) -> None:
    """Check that conversion lost no weight layer and replaced only what it should.

    Every Linear/Conv2d of the ANN exists in the SNN under the same name with
    the same weight shape; every ReLU became an IFNeuron; every BatchNorm2d
    became an Identity (folded). Raises AssertionError otherwise.
    """
    from .models import IFNeuron

    snn_modules = dict(snn.named_modules())
    for name, m in ann.named_modules():
        if list(m.children()):
            continue
        s = snn_modules.get(name)
        if s is None:
            raise AssertionError(f"layer '{name}' ({type(m).__name__}) is missing after conversion")
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            if type(s) is not type(m) or s.weight.shape != m.weight.shape:
                raise AssertionError(f"layer '{name}' changed from {m} to {s}")
            if (m.bias is not None) and (s.bias is None):
                raise AssertionError(f"bias of '{name}' was dropped")
        elif isinstance(m, nn.ReLU):
            if not isinstance(s, IFNeuron):
                raise AssertionError(f"activation '{name}' was not converted (got {type(s).__name__})")
        elif isinstance(m, nn.BatchNorm2d):
            if not isinstance(s, nn.Identity):
                raise AssertionError(f"BatchNorm2d '{name}' was not folded (got {type(s).__name__})")
        elif type(s) is not type(m):
            raise AssertionError(f"layer '{name}' changed type {type(m).__name__} -> {type(s).__name__}")


def check_target_profile(model: nn.Module, profile: str) -> None:
    """Check a converted SNN against a hardware model-format profile.

    ``"spinnaker"``: bias-free fully connected IF network, i.e. leaf modules are
    only nn.Linear (bias=False), IFNeuron, nn.Flatten, nn.Identity, nn.Dropout,
    with at least one IFNeuron, and the last weight layer is Linear. Format check
    only; SpiNNaker execution is not claimed (NC-02).
    """
    from .models import IFNeuron

    if profile != "spinnaker":
        raise ValueError(f"unknown target profile {profile!r} (available: 'spinnaker')")
    problems = []
    leaves = [(n, m) for n, m in model.named_modules() if not list(m.children())]
    for name, m in leaves:
        if isinstance(m, nn.Linear):
            if m.bias is not None:
                problems.append(f"'{name}' has a bias (the first SpiNNaker target is bias-free)")
        elif not isinstance(m, (IFNeuron, nn.Flatten, nn.Identity, nn.Dropout)):
            problems.append(f"'{name}' ({type(m).__name__}) is not part of the spinnaker profile")
    if not any(isinstance(m, IFNeuron) for _, m in leaves):
        problems.append("no IFNeuron found")
    weights = [m for _, m in leaves if isinstance(m, (nn.Linear, nn.Conv2d))]
    if not weights or not isinstance(weights[-1], nn.Linear):
        problems.append("the last weight layer must be nn.Linear")
    if problems:
        raise UnsupportedOperationError("model does not match the 'spinnaker' profile:\n  - "
                                        + "\n  - ".join(problems))


__all__ = ["UnsupportedOperationError", "SUPPORTED_LEAF_TYPES", "probe_model", "check_convertible",
           "assert_structure_preserved", "check_target_profile"]
