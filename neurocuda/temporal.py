"""
Explicit timestep semantics for SNN execution in NeuroCUDA.

Every inference path (cpu/gpu/loihi backends, verify, convert, finetune) runs a
spiking model through :func:`run_snn`. The semantics are:

Execution kinds (:func:`execution_kind`)
    ``"stepwise"``   The model keeps neuron state between calls (NeuroCUDA
                     ``IFNeuron``/``LIFNeuron``, or snnTorch neurons built with
                     ``init_hidden=True``). One call = one timestep. ``run_snn``
                     resets all neuron state, calls the model exactly ``T`` times,
                     and resets state again afterwards.
    ``"internal"``   The model runs its own time loop inside ``forward`` (e.g.
                     snnTorch neurons called with explicit membrane tensors).
                     ``run_snn`` calls it once. ``T`` cannot be forwarded: it must
                     be omitted, or match the model's declared
                     ``neurocuda_timesteps`` attribute.
    ``"stateless"``  No spiking neurons (an ANN). With constant analogue input
                     every timestep is identical, so it is evaluated once.
    A model can override detection with ``model.neurocuda_execution = <kind>``.

Static input, tensor ``x`` of shape (B, ...), ``input_mode="static"``
    ``encoding="analog"``: the same tensor ``x`` is presented at every step
    (constant input current into the first layer).

    ``encoding="rate"``: deterministic rate code. Intensities ``p`` must lie in
    [0, 1]; values outside raise ``ValueError`` unless ``clip=True``, which
    clamps them to [0, 1]. No other scaling is applied. Computed in float64::

        S(t) = floor((t + 1) * p + 0.5) - floor(t * p + 0.5),   t = 0 .. T-1

    ``S(t)`` is 0 or 1. The result is cast to ``x.dtype``. After ``T`` steps a
    pixel has emitted ``floor(T * p + 0.5)`` spikes (round half up), evenly
    spaced. ``p = 1`` spikes every step; ``p = 0`` never spikes.

Temporal input, tensor of shape (B, T, ...), ``input_mode="temporal"``
    Frame ``x[:, t]`` is presented at step ``t``. ``T`` is ``x.shape[1]``; an
    explicit ``T`` that differs raises ``ValueError``. ``encoding`` must be
    ``"analog"`` (frames are used as given).

State and reset
    State is reset before the first step and after the last step of every
    call, so independent calls (batches) cannot contaminate each other. Within
    a call, samples in a batch are independent because neuron state is
    element-wise. ``IFNeuron`` starts each sequence at ``v = threshold / 2``.

IF neuron (``neurocuda.models.IFNeuron``, eval mode), per step::

        v <- v + I(t);   s(t) = 1[v >= theta];   v <- v - theta * s(t)
        output y(t) = theta * s(t)      (graded: the next layer sees theta * s)

Output decoding
    The decoded output is the mean over the ``T`` steps of the model output:
    ``(1/T) * sum_t f(x_t)``. For a network ending in a non-spiking layer this
    is the time-averaged output current; argmax gives the class.

Bound (only under the stated assumptions)
    For one IF neuron in eval mode with constant analogue input ``I`` with
    ``0 <= I <= theta``, ``v(0) = theta/2`` and exact arithmetic, the membrane
    stays in [0, theta) after each step, which gives exactly
    ``N_T = floor(T * I / theta + 1/2)`` spikes in ``T`` steps, so
    ``|theta * N_T / T - I| <= theta / (2T)``. This is a single-neuron,
    single-layer statement. It is not a bound on network accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
import torch.nn as nn

from .models import IFNeuron, LIFNeuron, reset_spiking

DEFAULT_T = 64
EXECUTION_KINDS = ("stepwise", "internal", "stateless")
ENCODINGS = ("analog", "rate")
INPUT_MODES = ("static", "temporal")


def _snntorch_neurons(model):
    try:
        from snntorch import SpikingNeuron
    except Exception:  # pragma: no cover - snntorch is a core dependency
        return []
    return [m for m in model.modules() if isinstance(m, SpikingNeuron)]


def execution_kind(model: nn.Module) -> str:
    """Return ``"stepwise"``, ``"internal"`` or ``"stateless"`` (see module docstring)."""
    declared = getattr(model, "neurocuda_execution", None)
    if declared is not None:
        if declared not in EXECUTION_KINDS:
            raise ValueError(f"neurocuda_execution must be one of {EXECUTION_KINDS}, got {declared!r}")
        return declared
    if any(isinstance(m, (IFNeuron, LIFNeuron)) for m in model.modules()):
        return "stepwise"
    snn_neurons = _snntorch_neurons(model)
    if snn_neurons:
        if all(getattr(m, "init_hidden", False) for m in snn_neurons):
            return "stepwise"
        return "internal"
    return "stateless"


def reset_state(model: nn.Module) -> None:
    """Reset all neuron state (NeuroCUDA IF/LIF and snnTorch hidden state)."""
    reset_spiking(model)
    if any(getattr(m, "init_hidden", False) for m in _snntorch_neurons(model)):
        from snntorch import utils as snn_utils
        snn_utils.reset(model)


def rate_spikes(x: torch.Tensor, t: int, clip: bool = False) -> torch.Tensor:
    """Deterministic rate-coded spikes for step ``t`` (see module docstring)."""
    p = x.detach().to(torch.float64)
    if clip:
        p = p.clamp(0.0, 1.0)
    elif p.numel() and (p.min() < 0.0 or p.max() > 1.0):
        raise ValueError(
            f"rate encoding needs intensities in [0, 1]; got range "
            f"[{p.min().item():.4g}, {p.max().item():.4g}]. Pass clip=True to clamp.")
    s = torch.floor((t + 1) * p + 0.5) - torch.floor(t * p + 0.5)
    return s.to(dtype=x.dtype)


@dataclass
class RunResult:
    """Result of :func:`run_snn`.

    output:  decoded output, mean over executed steps, shape (B, ...).
    steps:   number of model forward calls actually executed
             (``None`` for internal-time models: the model's own loop).
    kind:    execution kind used.
    T:       timesteps requested/used (``None`` when not applicable).
    per_step: (steps, B, ...) model outputs per step, if ``record=True``.
    spikes:  {module name: (steps, B, ...) bool spike trace} for IF/LIF modules,
             if ``record=True``.
    inputs:  (steps, B, ...) inputs presented at each step, if ``record=True``.
    """

    output: torch.Tensor
    steps: Optional[int]
    kind: str
    T: Optional[int]
    encoding: str
    input_mode: str
    per_step: Optional[torch.Tensor] = None
    spikes: Dict[str, torch.Tensor] = field(default_factory=dict)
    inputs: Optional[torch.Tensor] = None


def _check_internal_T(model, T):
    if T is None:
        return getattr(model, "neurocuda_timesteps", None)
    declared = getattr(model, "neurocuda_timesteps", None)
    if declared is None:
        raise ValueError(
            "this model runs its own time loop inside forward(), so T cannot be forwarded to it. "
            "Omit T, or declare the model's timesteps with `model.neurocuda_timesteps = <int>`.")
    if int(declared) != int(T):
        raise ValueError(f"T={T} does not match the model's own time loop (neurocuda_timesteps={declared}).")
    return int(declared)


def run_snn(model: nn.Module, x: torch.Tensor, T: Optional[int] = None, *,
            encoding: str = "analog", input_mode: str = "static", clip: bool = False,
            record: bool = False, grad: bool = False) -> RunResult:
    """Run ``model`` on ``x`` with explicit timestep semantics (module docstring).

    ``T`` defaults to ``DEFAULT_T`` for static input and to ``x.shape[1]`` for
    temporal input. ``grad=True`` keeps the autograd graph across all steps
    (back-propagation through time within the sequence); otherwise runs under
    ``torch.no_grad()``. The model's train/eval mode is not changed.
    """
    if encoding not in ENCODINGS:
        raise ValueError(f"encoding must be one of {ENCODINGS}, got {encoding!r}")
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}, got {input_mode!r}")
    if input_mode == "temporal":
        if x.dim() < 3:
            raise ValueError("temporal input must have shape (B, T, ...)")
        if encoding != "analog":
            raise ValueError("temporal input is presented as given; use encoding='analog'")
        if T is not None and int(T) != x.shape[1]:
            raise ValueError(f"T={T} does not match the temporal input length {x.shape[1]}")
        T = x.shape[1]
    if T is not None and (int(T) != T or T < 1):
        raise ValueError(f"T must be a positive integer, got {T!r}")

    kind = execution_kind(model)
    ctx = torch.enable_grad() if grad else torch.no_grad()

    with ctx:
        if kind == "internal":
            if input_mode != "static" or encoding != "analog":
                raise ValueError("internal-time models accept only static analogue input")
            T_used = _check_internal_T(model, T)
            out = model(x)
            return RunResult(out, None, kind, T_used, encoding, input_mode,
                             per_step=out.unsqueeze(0) if record else None,
                             inputs=x.unsqueeze(0) if record else None)

        if T is None:
            T = DEFAULT_T
        T = int(T)

        if kind == "stateless" and input_mode == "static" and encoding == "analog":
            out = model(x)
            return RunResult(out, 1, kind, T, encoding, input_mode,
                             per_step=out.unsqueeze(0) if record else None,
                             inputs=x.unsqueeze(0) if record else None)

        spikes: Dict[str, list] = {}
        handles = []
        if record:
            for name, m in model.named_modules():
                if isinstance(m, (IFNeuron, LIFNeuron)):
                    spikes[name] = []
                    handles.append(m.register_forward_hook(
                        lambda mod, inp, out, _n=name: spikes[_n].append((out != 0).detach().clone())))
        per_step, inputs = [], []
        total = None
        reset_state(model)
        try:
            for t in range(T):
                if input_mode == "temporal":
                    xt = x[:, t]
                elif encoding == "rate":
                    xt = rate_spikes(x, t, clip=clip)
                else:
                    xt = x
                out_t = model(xt)
                total = out_t if total is None else total + out_t
                if record:
                    per_step.append(out_t.detach().clone())
                    inputs.append(xt.detach().clone())
        finally:
            for h in handles:
                h.remove()
            reset_state(model)

    return RunResult(
        output=total / T, steps=T, kind=kind, T=T, encoding=encoding, input_mode=input_mode,
        per_step=torch.stack(per_step) if record else None,
        spikes={k: torch.stack(v) for k, v in spikes.items()} if record else {},
        inputs=torch.stack(inputs) if record else None,
    )


def resolve_T(model: nn.Module, T: Optional[int] = None) -> Optional[int]:
    """T for a backend run: an explicit ``T`` wins; otherwise the ``T`` recorded on
    the compiled model by ``nc.compile()`` (``model.neurocuda_T``); otherwise
    ``None``, and :func:`run_snn` applies its defaults (``DEFAULT_T`` for static
    input, the sequence length for temporal input, the model's own loop for
    internal-time models)."""
    if T is not None:
        return T
    return getattr(model, "neurocuda_T", None)
