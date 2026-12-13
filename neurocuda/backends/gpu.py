"""GPU Backend — snnTorch with CUDA acceleration. Production-ready."""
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

    def compile(self, snn_model) -> Any:
        """Move model to GPU, return compiled model."""
        snn_model.to(self.device)
        snn_model.eval()
        return snn_model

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
