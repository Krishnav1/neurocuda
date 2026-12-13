"""GPU Backend — snnTorch with CUDA acceleration. Production-ready."""
import copy

import torch
from typing import Any

from ..temporal import run_snn, resolve_T


class GPUBackend:
    """Runs SNN on GPU using snnTorch. This is the default backend."""

    name = "gpu"
    description = "snnTorch GPU-accelerated SNN simulator (CUDA)"
    is_simulator = True

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        """Run SNN inference for T timesteps (see neurocuda.temporal).

        Uses CUDA when available, otherwise CPU (the device is reported in
        nc.compile() metadata). T defaults to the value given to nc.compile().
        """
        return run_snn(compiled_model, input_data.to(self.device),
                       resolve_T(compiled_model, T), **run_kwargs).output

    def benchmark(self, compiled_model, input_shape=(1, 3, 32, 32), T=None, iterations=100):
        """Measure latency of one full inference (all T timesteps)."""
        import time
        dummy = torch.randn(*input_shape, device=self.device)
        T = resolve_T(compiled_model, T)
        # Warmup
        for _ in range(10):
            _ = self.run(compiled_model, dummy, T)
        # Benchmark
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            _ = self.run(compiled_model, dummy, T)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return {
            "device": str(self.device),
            "latency_ms": (elapsed / iterations) * 1000,
            "throughput_ips": iterations / elapsed,
            "iterations": iterations,
            "T": T,
        }
