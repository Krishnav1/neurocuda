"""CPU Backend — Pure PyTorch inference, no GPU required. Edge deployment."""
import copy

import torch
from typing import Any

from ..temporal import run_snn, resolve_T


class CPUBackend:
    """Runs SNN on CPU. Works everywhere. No CUDA needed."""

    name = "cpu"
    description = "Pure PyTorch CPU SNN inference (works on any machine)"
    is_simulator = True

    def __init__(self):
        self.device = torch.device("cpu")

    compile_options = ("T",)

    def compile(self, snn_model, T=None) -> Any:
        """Return an eval-mode copy of the model on this backend's device.

        The caller's model is not modified. T, if given, becomes the default
        T of run() for this compiled model.
        """
        compiled = copy.deepcopy(snn_model).to(self.device).eval()
        compiled.neurocuda_T = T
        return compiled

    def run(self, compiled_model, input_data, T=None, **run_kwargs):
        """Run SNN inference on CPU for T timesteps (see neurocuda.temporal).

        T defaults to the value given to nc.compile(). run_kwargs (encoding,
        input_mode, clip) are passed to neurocuda.temporal.run_snn.
        """
        return run_snn(compiled_model, input_data.to(self.device),
                       resolve_T(compiled_model, T), **run_kwargs).output

    def benchmark(self, compiled_model, input_shape=(1, 3, 32, 32), T=None, iterations=50):
        """Measure CPU latency of one full inference (all T timesteps)."""
        import time
        dummy = torch.randn(*input_shape)
        T = resolve_T(compiled_model, T)
        for _ in range(5):
            _ = self.run(compiled_model, dummy, T)
        start = time.perf_counter()
        for _ in range(iterations):
            _ = self.run(compiled_model, dummy, T)
        elapsed = time.perf_counter() - start
        return {
            "device": "cpu",
            "latency_ms": (elapsed / iterations) * 1000,
            "throughput_ips": iterations / elapsed,
            "iterations": iterations,
            "T": T,
        }
