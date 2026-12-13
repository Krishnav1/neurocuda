"""
NeuroCUDA Compiler — Unified Multi-Backend Deployment
======================================================
One API. Any model. Any chip.

neurocuda.compile(model, target="loihi3")
neurocuda.compile(model, target="gpu")
neurocuda.compile(model, target="cpu")
"""
import copy
from typing import Any, Dict

import torch

from .backends import get_backend, BACKENDS
from .temporal import DEFAULT_T, _check_internal_T, execution_kind

# Backends whose compiled model is an executable torch module (run via run_snn).
TORCH_EXECUTED = ("gpu", "cpu", "loihi")


def _check_T(T):
    if T is None:
        return
    if isinstance(T, bool) or not isinstance(T, int) or T < 1:
        raise ValueError(f"T must be a positive integer, got {T!r}")


def compile(
    model: torch.nn.Module,
    target: str = "gpu",
    T: int = None,
    calibrate: bool = None,
    calib_loader=None,
    percentile: float = None,
    validate: bool = False,
    test_loader=None,
) -> Dict[str, Any]:
    """
    Compile a converted SNN for a target backend.

    The caller's model is never modified: the backend compiles a deep copy
    (parameters, buffers, device and train/eval mode of ``model`` stay as they were).

    Args:
        model: Converted SNN model (from neurocuda.convert()).
        target: Backend name, see neurocuda.list_backends().
        T: Inference timesteps. Forwarded to the backend and recorded on the
           compiled model, where it becomes the default T of backend.run().
           ``None``: static input runs DEFAULT_T (64) steps, temporal input its
           own length. For a model that runs its own time loop (see
           neurocuda.temporal) T must be None or equal model.neurocuda_timesteps.
        calibrate: Backend weight calibration. Supported only by "loihi"
           (8-bit weight quantisation; default True there). Any explicit value
           for another backend raises ValueError.
        calib_loader, percentile: Not implemented by any backend in this
           version. Passing a value raises ValueError instead of being ignored.
        validate, test_loader: Optional accuracy check of the compiled model,
           run with backend.run() for T steps. Use validation data here; final
           test data belongs to a separate, one-time evaluation.

    Returns:
        Dict with compiled_model, backend (with .run(), .benchmark()), metadata
        (target, T actually used, execution kind, device, energy estimate if the
        backend provides one, accuracy if validated).

    Example:
        result = nc.compile(snn, target="loihi", T=32)
        output = result["backend"].run(result["compiled_model"], input_data)
    """
    _check_T(T)
    backend = get_backend(target)
    options = getattr(backend, "compile_options", ("T",))

    if calibrate is not None and "calibrate" not in options:
        raise ValueError(f"calibrate is not supported by the '{target}' backend "
                         f"(supported compile options: {', '.join(options)})")
    if calib_loader is not None:
        raise ValueError("calib_loader is not implemented by any backend in this version; "
                         "it was previously accepted and ignored")
    if percentile is not None:
        raise ValueError("percentile is not implemented by any backend in this version; "
                         "it was previously accepted and ignored")

    kind = execution_kind(model) if isinstance(model, torch.nn.Module) else None
    T_used = T
    if kind == "internal":
        T_used = _check_internal_T(model, T)
    elif kind in ("stepwise", "stateless") and T is None:
        T_used = DEFAULT_T

    backend_kwargs = {}
    if T is not None:
        backend_kwargs["T"] = T
    if calibrate is not None:
        backend_kwargs["calibrate"] = calibrate

    compiled = backend.compile(copy.deepcopy(model), **backend_kwargs)
    if isinstance(compiled, torch.nn.Module):
        compiled.neurocuda_T = T

    energy = None
    if hasattr(backend, "estimate_energy"):
        energy = backend.estimate_energy(compiled, T=T_used if T_used is not None else DEFAULT_T)

    accuracy = None
    if validate and test_loader is not None:
        correct, total = 0, 0
        for data, target_labels in test_loader:
            out = backend.run(compiled, data, T)
            correct += out.argmax(1).cpu().eq(target_labels.cpu()).sum().item()
            total += target_labels.size(0)
        accuracy = 100.0 * correct / total

    device = None
    if isinstance(compiled, torch.nn.Module):
        p = next(compiled.parameters(), None)
        device = str(p.device) if p is not None else None

    return {
        "compiled_model": compiled,
        "backend": backend,
        "metadata": {
            "target": target,
            "backend_description": backend.description,
            "T": T_used,
            "T_requested": T,
            "execution_kind": kind,
            "calibrate": calibrate,
            "device": device,
            "is_simulator": backend.is_simulator,
            "energy": energy,
            "accuracy": accuracy,
        },
    }


def list_backends() -> Dict[str, str]:
    """List all available compilation targets."""
    return {name: cls().description for name, cls in BACKENDS.items()}


def benchmark(model, target: str = "gpu", input_shape=(1, 3, 32, 32), T=None, iterations=100):
    """Benchmark one full T-step inference of a compiled copy of ``model``."""
    _check_T(T)
    backend = get_backend(target)
    compiled = backend.compile(copy.deepcopy(model))
    return backend.benchmark(compiled, input_shape, T, iterations)
