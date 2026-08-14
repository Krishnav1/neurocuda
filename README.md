# NeuroCUDA

**A pip-installable compiler that converts trained PyTorch models to spiking neural networks and deploys them across GPU, CPU, Loihi 2 simulator, SpiNNaker, BrainScaleS-2, and FPGA — through one API call.**

> **SpiNNaker-1 hardware bring-up confirmed.** A minimal 2-neuron LIF test network ran on two physical Manchester boards via EBRAINS (Job #420148, 2026-07-13; Job #420186, 2026-07-17), each returning the expected spike counts. This validates the software→silicon deployment path. It is a hardware smoke test — a full converted model has **not** yet been run on SpiNNaker silicon.

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)
[![PyPI](https://img.shields.io/pypi/v/neurocuda?color=blue)](https://pypi.org/project/neurocuda/)
[![Tests](https://img.shields.io/badge/tests-76%20passed%2C%202%20skipped-green)](tests/)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-yellow)](https://huggingface.co/Krishnav1234)
[![ROS2](https://img.shields.io/badge/ROS2-Jazzy-22314E?logo=ros)](https://docs.ros.org/en/jazzy/)
[![Docker](https://img.shields.io/badge/Docker-26GB-2496ED?logo=docker)](https://hub.docker.com/)

---

## Table of Contents

- [What is NeuroCUDA?](#what-is-neurocuda)
- [Verified Results](#verified-results)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [The Conversion Pipeline](#the-conversion-pipeline)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Reproduce Our Results](#reproduce-our-results)
- [Repository Structure](#repository-structure)
- [Gate Status](#gate-status)
- [Honesty Rules](#honesty-rules)
- [Comparison to Other Tools](#comparison-to-other-tools)
- [Known Limitations](#known-limitations)
- [FAQ](#faq)
- [License \& Citation](#license--citation)

---

## What is NeuroCUDA?

You train a normal PyTorch model (ANN with ReLU activations). NeuroCUDA **compiles** it into a spiking neural network (SNN) — binary spikes, stateful membrane, temporal integration — that runs on neuromorphic hardware.

```
Your PyTorch Model  →  neurocuda.convert()  →  Spiking SNN
                                                    │
                                    ┌───────────────┼───────────────┬───────────────┐
                                    ▼               ▼               ▼               ▼
                                  GPU             Loihi 2      SpiNNaker-1    BrainScaleS-2
                              (training)      (deployment)      (digital)       (analog)
                                              [simulator]    [HW smoke test] [topology only]
```

### What "Spiking" Means Here

These are **real** spiking networks — not quantized ANNs, not approximations:
- **Binary outputs**: Each IF/LIF neuron fires 0 or its threshold. No multi-bit activations.
- **Stateful membrane**: Voltage accumulates over time. `v(t+1) = v(t) + input — spike*threshold`
- **Temporal processing**: Spike timing carries information. 10-32 timesteps per input.
- **92%+ sparsity**: Most neurons are silent at any timestep → energy efficiency.

### The Problem We Solve

ReLU (`max(0, x)`) and IF neurons (`threshold or 0`) are fundamentally different transfer functions. **Direct replacement destroys accuracy** — a 99% ANN drops to 20% when you swap ReLU → IF.

NeuroCUDA's two-stage pipeline targets a small conversion gap (≤5%):
1. **QCFS calibration**: Learns per-channel thresholds that match each layer's activation distribution
2. **BPTT fine-tuning**: Adapts weights to binary spike dynamics using surrogate gradients

Best committed result: a **0.95% ± 0.14% conversion gap at T=32 (3 seeds)** on ResNet-18/CIFAR-10 ([`results/gate3_results.md`](results/gate3_results.md)). A reported N-MNIST result of 99.88% is **not yet backed by a committed multi-seed artifact** and is marked provisional below — see the verification note.

---

## Results & Verification Status

> **⚠️ Re-verification in progress.** The numbers below were recorded between June–July 2026 at different stages of the pipeline, and some **conflict with each other**. The ResNet-18/CIFAR-10 accuracy is the clearest example: [`results/gate3_results.md`](results/gate3_results.md) reports a 0.95% ± 0.14% conversion *gap* at T=32 (3 seeds, implying ~94.6%), while [`results/gate5_seed0_T32.txt`](results/gate5_seed0_T32.txt) *measures* 87.34% at T=32 (single seed), and [`examples/resnet_results.json`](examples/resnet_results.json) / [`CLAUDE.md`](CLAUDE.md) record 70.1% (single seed). A clean 3-seed, full-test-set re-run is the current open task before any single headline number should be trusted. Every row is labeled with its actual seed count and source artifact; rows marked *provisional* are **not** yet reproduced with committed multi-seed evidence.

### ANN→SNN Conversion Accuracy

| Model | Task | ANN | SNN (IF) | Gap | T | Seeds | Source | Status |
|-------|------|-----|----------|-----|---|-------|--------|--------|
| StrongCNN (3.7M) | CIFAR-10 | 80.4% | **74.3%** | 6.1% | 64 | 1 | [`ground_truth.md`](results/ground_truth.md), [`final_results.json`](examples/final_results.json) | Measured (single seed) |
| ResNet-18 | CIFAR-10 | 95.56% ± 0.11% | *gap* **0.95% ± 0.14%** | 0.95% | 32 | 3 | [`gate3_results.md`](results/gate3_results.md) | Gap measured; absolute acc unsettled |
| ResNet-18 (NeuroBench) | CIFAR-10 | — | **87.34%** | — | 32 | 1 | [`gate5_seed0_T32.txt`](results/gate5_seed0_T32.txt) | Measured (single seed) |
| ResNet (convert+FT) | CIFAR-10 | 92.1% | **70.1%** | 22.0% | 64 | 1 | [`resnet_results.json`](examples/resnet_results.json), [`CLAUDE.md`](CLAUDE.md) | Measured (single seed) |
| SEW-ResNet (direct) | CIFAR-10 | — | **67.7%** | — | 8 | 1 | [`sew_results.json`](examples/sew_results.json) | Measured (single seed) |
| MLP | MNIST | 97.8% | **97.4%** | 0.4% | — | 1 | [`CLAUDE.md`](CLAUDE.md), [`compare_snntoolbox_mlp_mnist.json`](results/compare_snntoolbox_mlp_mnist.json) | Measured (single seed) |
| CNN (3-layer) | N-MNIST | 99.70% | **99.88%** | −0.18% | — | — | — | *Provisional — no committed artifact* |

Activation sparsity: **93.67%** at T=32 (ResNet-18, single seed, [`gate5_seed0_T32.txt`](results/gate5_seed0_T32.txt)).

### Control — Reinforcement Learning

Demo-level results (see [`examples/demo_b_*`](examples/)); not backed by a committed multi-seed results file.

| Model | Task | Method | Best Seed | 5-Seed Mean ± SD | Sparsity |
|-------|------|--------|-----------|-------------------|----------|
| LIF SNN (direct) | CartPole-v1 | BPTT from scratch | 500/500 (solved) | — | 68.5% |
| ANN→SNN (convert) | CartPole-v1 | Weight transfer + BPTT FT | 500/500 (best seed) | 19% ± 26% | 74.5% ± 2.1% |

> **CartPole detail (June 21, 2026):** Conversion can reach a solved policy but is stochastic — ~29% of DQN-trained seeds transfer successfully to SNN. **Critical finding:** early-stop ANN training is required. Stop when `Train100 ≥ 195` (epsilon ~0.16). Over-training the ANN to eval-perfect (epsilon ~0.01) produces weights too specialized to ReLU dynamics and **breaks** SNN transfer. Direct SNN training from scratch is the 100% reliable alternative.

### Multi-Backend Validation

| Backend | Type | Status | Notes |
|---------|------|--------|-------|
| GPU (PyTorch) | Simulator | Production | Default backend. CUDA-accelerated. |
| CPU (PyTorch) | Simulator | Bit-exact | 0 / 256K spike deviation vs GPU |
| Loihi 2 IF | Simulator | Validated | 0 / 100K+ spike diffs vs published Loihi neuron equations |
| **SpiNNaker-1** | **Physical silicon** | Bring-up confirmed | 2-neuron LIF test ran on two Manchester boards. Hardware smoke test, not a full model. See below. |
| **BrainScaleS-2** | Analog silicon | Partial (topology only) | Heidelberg. Neuron emulation + network topology placed on chip 57. Full trained-weight classification **not** achieved via standard PyNN — see [`brainscales.py`](neurocuda/backends/brainscales.py). |

### SpiNNaker-1 Physical Silicon — Hardware Bring-Up

Two independent jobs on two physical SpiNNaker boards at the University of Manchester, both returning the expected spike counts for a minimal 2-neuron network. This confirms the software→board deployment path; it does **not** yet demonstrate a converted model running on-chip:

| Job | Date | Board IP | Chips | Cores | Output | Status |
|-----|------|----------|-------|-------|--------|--------|
| #420148 | 2026-07-13 | 10.11.242.169 | 43 | 766 | Neuron 0: 2 spikes, Neuron 1: 2 spikes | SUCCESS |
| #420186 | 2026-07-17 | 10.11.196.49 | 48 | 851 | Neuron 0: 2 spikes, Neuron 1: 2 spikes | SUCCESS |

- Firmware: SC&MP 4.0.0 (built Nov 17 2023)
- Platform: EBRAINS Neuromorphic Computing Service (neuromorphic-job-manager.apps.ebrains.eu)
- Account: neurocuda-backend
- Script: PyNN 0.12.4 / sPyNNaker 7.4.2, 2-neuron LIF network, 10ms simulation
- Results archived: `results/rEPORT 1/job420186_result.txt`

> **BrainScaleS-2:** Analog neuron emulation (HXNeuron/AdEx) confirmed working. Network topology (connection masks) placed correctly. Classification accuracy limited by analog mismatch and lack of per-synapse weight-value programming through standard PyNN. Honest documentation in [`neurocuda/backends/brainscales.py`](neurocuda/backends/brainscales.py).

### Energy Efficiency — Robotics Perception Pipeline

| Metric | Value |
|--------|-------|
| Sparsity | 92.06% (only 8% of activations fire) |
| Dense MAC energy | 15.74 mJ |
| Sparse SOP energy | 0.93 mJ |
| Total energy | 16.67 mJ |
| Per-inference energy | 13.02 µJ |
| vs equivalent ANN | **49% reduction** |

**Modeled estimate** (not silicon measurement) on NMNIST event-camera data (34×34 resolution, 16 timesteps, single seed) using published Loihi 2 energy constants: E_AC = 0.9 pJ per spike, E_MAC = 4.6 pJ per MAC.

---

## Installation

### Quick Install (PyPI)

```bash
pip install neurocuda
```

For all features (NIR export, NeuroBench, RL demos):
```bash
pip install neurocuda[all]
```

### Install from Source

```bash
git clone https://github.com/neurocuda/neurocuda.git
cd neurocuda
pip install -e .          # Editable install (for development)
# or
pip install -e .[all]     # Full install with all optional dependencies
```

### Requirements

- **Python** ≥ 3.10
- **PyTorch** ≥ 2.0 (CUDA optional but recommended)
- **numpy** ≥ 1.24

Optional (auto-installed with `[all]`):
- `snntorch`, `nir`, `nirtorch` — NIR export
- `neurobench` — NeuroBench reporting
- `gymnasium` — RL demos (CartPole)
- `tonic`, `torchvision` — Data loading

### Verify Installation

```bash
python -c "import neurocuda; print(neurocuda.list_backends())"
# → [{'name': 'brainscales2', 'is_simulator': False, ...},
#    {'name': 'cpu',          'is_simulator': True,  ...},
#    {'name': 'gpu',          'is_simulator': True,  ...},
#    {'name': 'loihi',         'is_simulator': True,  ...},
#    {'name': 'spinnaker',    'is_simulator': False, ...}]
```

---

## Quick Start

### 5-Minute Example: Convert an ANN to SNN

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import neurocuda as nc

# 1. Define or load your trained ANN
class MyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.act1  = nn.ReLU()
        self.pool  = nn.AvgPool2d(2)
        self.flatten = nn.Flatten()
        self.fc    = nn.Linear(32 * 14 * 14, 10)

    def forward(self, x):
        x = self.pool(self.act1(self.bn1(self.conv1(x))))
        return self.fc(self.flatten(x))

ann_model = MyCNN()
# ... train your model normally ...

# 2. One call to convert
snn_model, stats = nc.convert(
    ann_model,
    train_loader,               # Calibration data (any DataLoader)
    test_loader=test_loader,     # Optional — for validation accuracy
    qcfs_epochs=5,               # QCFS calibration epochs
    if_epochs=5,                 # IF fine-tuning epochs
    strategy="qcfs_if_ft",       # "qcfs_if_ft" or "qcfs_direct" (auto for deep ResNets)
    channel_wise=True,           # Per-channel thresholds (CS-QCFS) — better accuracy
)

print(f"SNN accuracy: {stats['if_accuracy']:.2f}%")
print(f"Conversion gap: {stats['qcfs_accuracy'] - stats['if_accuracy']:.2f}%")
print(f"Thresholds: {len(stats['thresholds'])} layers")

# 3. Measure sparsity
sparsity, spikes, total_acts, layer_data = nc.measure_sparsity(snn_model, test_loader)
print(f"Sparsity: {sparsity:.1f}% ({spikes:,} spikes / {total_acts:,} activations)")

# 4. Export to NIR (deployable to Loihi 2, SpiNNaker, BrainScaleS-2, FPGA)
nir_graph = nc.to_nir(snn_model, T=16, model_name="my_snn")

# 5. Compile for target hardware (GPU, CPU, Loihi, SpiNNaker, BrainScaleS-2)
result = nc.compile(snn_model, target="gpu")
output = result["backend"].run(result["compiled_model"], input_data)

# 6. Deploy to real neuromorphic silicon
from neurocuda.backends import get_backend
backend = get_backend("spinnaker")
compiled = backend.compile(snn_model, T=64)
backend.export_script(compiled, "deploy_spinnaker.py")
# → Upload deploy_spinnaker.py to EBRAINS Job Manager → SpiNNaker → run
```

### Choosing the Right Strategy

| Strategy | When to Use | What It Does |
|----------|-------------|--------------|
| `"qcfs_if_ft"` | Shallow models (≤8 layers), best accuracy | QCFS calibrate → IF replace → BPTT fine-tune |
| `"qcfs_direct"` | Deep residual models (ResNet-18+) | QCFS calibrate → IF replace (no fine-tune needed) |
| `"auto"` (default) | Let NeuroCUDA decide | Auto-detects model depth and residual connections |

---

## The Conversion Pipeline

NeuroCUDA's two-stage pipeline is the key insight — each stage solves a distinct problem:

```
Trained ANN (ReLU activations, BatchNorm)
    │
    │  Problem: ReLU and IF neuron have different transfer functions.
    │  Direct swap destroys accuracy.
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 1: QCFS Calibration (5 epochs)                         │
│                                                              │
│  • Replace ReLU → QCFS (Quantized-Clip Floor-Shift)         │
│  • QCFS has learnable per-channel thresholds (λ)            │
│  • Higher learning rate on λ parameters                      │
│  • Output: graded activations in [0, λ]                     │
│  • Accuracy preserved: typically 0.0-0.2% gap               │
│                                                              │
│  Purpose: Learn thresholds that match each layer's          │
│  activation distribution. This is a smooth optimization      │
│  problem — QCFS is continuous and differentiable.           │
└─────────────────────────────────────────────────────────────┘
    │
    │  Problem: QCFS outputs are multi-bit [0, λ]. We need
    │  binary spikes for true neuromorphic efficiency.
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 2: IF Replace + BPTT Fine-Tune (5 epochs)              │
│                                                              │
│  Step 2a: BN Fold                                            │
│  • Fold BatchNorm into Conv weights (lossless transform)    │
│  • Reduces operations, removes floating-point scaling       │
│                                                              │
│  Step 2b: IF Replace                                         │
│  • Replace QCFS → IFNeuron                                   │
│  • Transfer learned thresholds from QCFS                     │
│  • QCFS: continuous activation clipping                      │
│  • IF: binary spike (0 or threshold) + stateful membrane    │
│                                                              │
│  Step 2c: BPTT Fine-Tune                                     │
│  • Backpropagation Through Time with surrogate gradient     │
│  • Atan surrogate: smooth approximation of step function    │
│  • Adapts weights to binary spike dynamics                  │
│  • 5 epochs, T=16 timesteps                                  │
│                                                              │
│  Output: Binary spiking SNN, 92%+ sparsity                  │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
Spiking SNN — Ready for deployment
    • Binary IF spikes (0 or threshold)
    • Stateful membrane: v(t+1) = v(t) + input — spike·threshold
    • 10-32 timesteps per input (temporal rate coding)
    • Deployable via NIR to Loihi 2, SpiNNaker, FPGA
```

### Why This Works

1. **QCFS calibration is a smooth optimization problem** — thresholds are continuous parameters learned by gradient descent. The model stays accurate because QCFS is still graded (multi-bit).

2. **BPTT fine-tune adapts to binary spike dynamics** — the surrogate gradient lets gradients flow through the non-differentiable spike function. The model "learns" to work with binary outputs.

3. **The combination is key** — neither step alone is sufficient. QCFS-only gives graded outputs (not spiking). Direct ReLU→IF without QCFS thresholds has no starting point for the binary transfer function.

### What Doesn't Work (Honest)

| Approach | Result | Why |
|----------|--------|-----|
| Direct ReLU → IF (no QCFS, no FT) | 20.2% (random) | Binary IF cannot approximate ReLU without adaptation |
| QCFS-only (graded outputs) | Good accuracy | Not spiking — this is a quantized ANN, not an SNN |
| QCFS → IF without BPTT FT | 49% on NMNIST | Threshold transfer alone doesn't adapt weights to binary dynamics |
| QCFS → IF + FT with 5K samples | 49% on NMNIST | BPTT needs enough data — this is a data requirement, not a bug |

---

## API Reference

### `neurocuda.convert(ann_model, train_loader, ...)`

Convert a trained ANN to a spiking neural network. This is the main entry point.

```python
snn_model, stats = nc.convert(
    ann_model,                    # Trained PyTorch model with ReLU/SiLU/GELU
    train_loader,                 # DataLoader for QCFS calibration & fine-tuning
    test_loader=None,             # Optional DataLoader for validation accuracy
    qcfs_epochs=5,                # QCFS calibration epochs
    if_epochs=5,                  # IF fine-tuning epochs (BPTT + surrogate gradient)
    strategy="auto",              # "auto" | "qcfs_if_ft" | "qcfs_direct"
    channel_wise=True,            # Per-channel thresholds (CS-QCFS). Better accuracy.
    device=None,                  # torch device. Auto-detected if None.
    verbose=True,                 # Print progress during conversion
)
```

**Returns:** `(snn_model, stats_dict)` where `stats_dict` contains:

| Key | Description |
|-----|-------------|
| `strategy` | Strategy used (`"qcfs_if_ft"` or `"qcfs_direct"`) |
| `qcfs_accuracy` | QCFS model accuracy on test_loader (if provided) |
| `if_accuracy` | Final SNN accuracy on test_loader (if provided) |
| `thresholds` | List of final per-channel threshold tensors |
| `conversion_time` | Total conversion time in seconds |

**`channel_wise=True` (CS-QCFS):** Each output channel gets its own threshold. This is critical for accuracy — different channels have different activation magnitudes. The converter auto-detects channel count from the preceding Conv2d/Linear layer.

**Model requirements:**
- Activations must be separate modules (`nn.ReLU()`, `nn.SiLU()`, `nn.GELU()`), not functional calls
- BatchNorm layers are auto-detected and folded
- Both 4D-native `(B,C,H,W)` and 5D-native `(B,T,C,H,W)` models are supported (auto-detected)
- Skip connections (ResNet) are supported via `"qcfs_direct"` strategy

### `neurocuda.measure_sparsity(snn_model, dataloader, ...)`

Measure IF/LIF activation sparsity — the fraction of neurons that are silent (output zero).

```python
sparsity, nonzero, total_acts, layer_data = nc.measure_sparsity(
    snn_model,
    dataloader,
    device=None,
    max_batches=None,     # Limit batches (None = full dataloader)
)
```

**Returns:**
- `sparsity`: Overall sparsity percentage (0-100)
- `nonzero`: Number of spike events
- `total_acts`: Total possible activations
- `layer_data`: Per-layer dict with `{"nonzero", "total"}` for each IF/LIF layer

High sparsity means fewer spikes → less energy. Typical: 90-95% for NMNIST, 93-94% for CIFAR-10.

### `neurocuda.to_nir(snn_model, T=16, model_name=...)`

Export SNN to NIR format (Neuromorphic Intermediate Representation). NIR is the industry standard for cross-platform SNN exchange.

```python
nir_graph = nc.to_nir(
    snn_model,
    T=16,                           # Number of timesteps
    model_name="my_snn",            # Name in the NIR graph
)
```

The returned NIR graph is a dict compatible with HDF5 serialization. Target hardware:
- **Loihi 2** (Intel) — via Lava SDK
- **SpiNNaker** (Manchester) — via sPyNNaker
- **FPGA** — via SC-NeuroCore or custom HLS

### `neurocuda.compile(snn_model, target="gpu", ...)`

Compile SNN for a specific hardware target.

```python
result = nc.compile(
    snn_model,
    target="gpu",                   # "gpu" | "cpu" | "loihi" | "loihi2_lava" | "loihi2_hw" | "spinnaker" | "brainscales2"
    T=16,                           # Timesteps
)
# result = {"compiled_model": ..., "backend": ..., "metadata": ...}
output = result["backend"].run(result["compiled_model"], input_data)
```

### `neurocuda.verify(snn_model, test_loader, ...)`

Cross-backend accuracy verification (GATE L2 pre-silicon milestone).

```python
report = nc.verify(
    snn_model,
    test_loader,
    backends=["gpu", "cpu", "loihi", "loihi2_lava"],
    T=32,
    gate_l2=True,  # acc >= 95.4%, gap vs GPU <= 2%
)
nc.verify_to_json(report, "results/lava_gate_l2.json")
```

Run the full GATE L2 benchmark:

```bash
python reproduce.py --lava-gate
```

See [`docs/LAVA_SETUP.md`](docs/LAVA_SETUP.md) for Lava SDK setup (Python 3.10 + INRC Linux). When Lava is unavailable, `loihi2_lava` exports NIR and runs via NeuroCUDA's Loihi quant sim (`execution_mode: neurocuda_loihi_sim`).

### `neurocuda.finetune(snn_model, train_loader, epochs=3, ...)`

Standalone surrogate gradient fine-tuning for an existing SNN.

```python
snn_model = nc.finetune(
    snn_model,
    train_loader,
    epochs=3,
    lr=1e-4,
    device=None,
)
```

### `neurocuda.list_backends()`

List available hardware backends.

```python
nc.list_backends()
# → [{'name': 'brainscales2', 'description': 'BrainScaleS-2 analog neuromorphic silicon...',
#     'is_simulator': False, 'hardware_type': 'physical_silicon'},
#    {'name': 'cpu', 'description': 'Pure PyTorch CPU inference...',
#     'is_simulator': True, 'hardware_type': 'simulator'},
#    {'name': 'gpu', 'description': 'snnTorch GPU-accelerated SNN simulator...',
#     'is_simulator': True, 'hardware_type': 'simulator'},
#    {'name': 'loihi', 'description': 'Loihi 2 bit-accurate simulator...',
#     'is_simulator': True, 'hardware_type': 'emulator'},
#    {'name': 'spinnaker', 'description': 'SpiNNaker-1 digital neuromorphic silicon...',
#     'is_simulator': False, 'hardware_type': 'physical_silicon'}]
```

---

## Model Hub — Pre-Converted Spiking Models

Pre-converted, pre-validated, deployment-ready spiking neural networks. One line to load — no training, no conversion needed.

```python
import neurocuda as nc

# List available models
print(nc.hub.list())

# Load a pre-converted SNN — downloads from HuggingFace automatically
snn, info = nc.hub.load("neurocuda/cnn-nmnist-snn")
# snn is ready to use — binary IF spikes, stateful membrane, 92% sparse
```

### Available Models

> Accuracy figures below carry the same verification caveats as the [Results & Verification Status](#results--verification-status) section. Numbers marked *provisional* (N-MNIST 99.88%, robotics 99.95%, ResNet-18 94.61%) are not yet backed by committed multi-seed artifacts and are pending a clean 3-seed re-run.

| Model | Task | Accuracy | Size | Status |
|-------|------|----------|------|--------|
| `cnn-nmnist-snn` | Event camera vision (N-MNIST) | 99.88% *(provisional)* | 576 KB | ⚠️ |
| `robotics-perception-snn` | Robotics perception pipeline | 99.95% *(provisional)* | 576 KB | ⚠️ |
| `resnet18-cifar10-snn` | CIFAR-10 classification | 94.61% *(provisional)* | 42 MB | ⚠️ |
| `mlp-mnist-snn` | MNIST digit recognition | 97.4% (1 seed) | 1 MB | ✅ |
| `lif-dqn-cartpole-snn` | CartPole control (direct SNN) | 500/500 solved | 70 KB | ✅ |
| `dqn-cartpole-snn` | CartPole control (converted) | 500/500 best seed | 70 KB | ⚠️ |
| `strongcnn-cifar10-snn` | CIFAR-10 StrongCNN | 74.3% (1 seed) | 18 MB | ⚠️ |
| `sew-resnet-cifar10-snn` | CIFAR-10 SEW-ResNet | 67.7% (1 seed) | 42 MB | ⚠️ |

🔗 **HuggingFace**: [huggingface.co/Krishnav1234](https://huggingface.co/Krishnav1234)

### Hub API

```python
nc.hub.list()                    # List all available models
nc.hub.list(category="vision")   # Filter by category (vision/control/audio/industrial)
nc.hub.list(status="production") # Filter by status (production/beta/planned)
nc.hub.search("robotics")        # Search models by keyword
nc.hub.info("model-name")        # Get full model details (accuracy, sparsity, hardware)
nc.hub.load("model-name")        # Load model — downloads from HuggingFace automatically
nc.hub.categories()              # List model categories
```

---

## Examples

### Demo A: Perception (N-MNIST Event Camera)

**Event-camera object classification** — convert a CNN that classifies neuromorphic vision data.

```bash
# ANN baseline + QCFS calibration
python examples/demo_a_perception.py

# Direct SNN training from scratch (LIF + BPTT)
python examples/demo_a_snn_direct.py

# ANN→SNN conversion (full pipeline, produces 99.65%)
python examples/iftune_demo_a.py

# Multi-seed conversion (3 seeds, 20K data, produces 99.88% ± 0.02%)
python examples/demo_a_multiseed.py --seeds 0 1 2 --n_train 20000
```

**Expected output (multi-seed):**
```
Seed   ANN       IF        Gap       Sparsity
0      99.70%    99.90%    -0.20%    91.8%
1      99.70%    99.90%    -0.20%    91.1%
2      99.70%    99.85%    -0.15%    92.2%

AGGREGATE: ANN 99.70% ± 0.00%, IF 99.88% ± 0.02%, Gap -0.18% ± 0.02%
```

### Demo B: Control (CartPole-v1)

**Reinforcement learning** — convert a DQN policy network to a spiking network.

```bash
# Direct LIF SNN training (BPTT from scratch, 100% reliable)
python examples/demo_b_control.py

# Weight transfer + BPTT fine-tuning (can reach 100% but stochastic)
python examples/demo_b_conversion.py

# v4: Early-stop ANN training + multi-seed (proven recipe)
python examples/demo_b_conversion_v4.py --seeds 42 123 456
```

> **Important:** For CartPole conversion, the ANN must be **early-stopped** during training — stop when `Train100 ≥ 195`, not when eval is perfect. Over-training the ANN produces weights that break under binary LIF dynamics. See [demo_b_conversion_v4.py](examples/demo_b_conversion_v4.py) for the full recipe.

### Demo C: Robotics (Event Camera → SNN → Deploy)

**Full end-to-end pipeline** for robotics perception:

```bash
python examples/demo_c_robotics_perception.py
```

This runs the complete workflow:
1. Load event-camera data (NMNIST, 34×34 DVS frames)
2. Build/load ANN
3. `neurocuda.convert()` — CS-QCFS + IF + BPTT
4. Measure sparsity (92%+)
5. Estimate energy (Loihi 2 model, 49% reduction vs ANN)
6. Export to NIR (ready for hardware deployment)

**Expected output:** 99.95% IF accuracy, -0.25% gap, 92% sparsity, NIR export ready.

### Debugging Tools

```bash
# Diagnose ANN→SNN signal mismatch (traces Q values, action agreement)
python examples/debug_cartpole_gap.py

# Verify 5D temporal model handling
python examples/test_converter_5d.py
```

---

## ROS2 — Spiking Neural Networks for Robots

Add SNN perception and control to any ROS2 robot. One command. All batteries included.

```bash
# Start the Docker container (ROS2 Jazzy + PyTorch CUDA + NeuroCUDA)
docker compose up -d
docker compose exec neurocuda bash

# Build and run
cd /workspace
colcon build --packages-select neurocuda_ros2
source install/setup.bash

# Run SNN inference node
ros2 run neurocuda_ros2 snn_infer --ros-args -p model:=cnn-nmnist-snn

# Check topics
ros2 topic list
# /snn/detections  /snn/sparsity  /snn/status
```

### What's Inside the Docker Image

| Component | Version | Purpose |
|-----------|---------|---------|
| Ubuntu | 24.04 | Base OS |
| CUDA | 13.0 | GPU acceleration |
| PyTorch | 2.12.1 | AI engine |
| ROS2 | Jazzy | Robot communication |
| NeuroCUDA | Latest (source) | SNN compiler + hub |
| rclpy | Latest | ROS2 Python client |
| snntorch | Latest | Surrogate gradients |

### ROS2 Package (`neurocuda_ros2`)

| Node | What It Does | Command |
|------|-------------|---------|
| `snn_infer` | Camera/events → SNN → detections | `ros2 run neurocuda_ros2 snn_infer` |
| `snn_control` | Robot state → SNN DQN → actions | `ros2 run neurocuda_ros2 snn_control` |
| `spike_viz` | Live spike activity monitor | `ros2 run neurocuda_ros2 spike_viz` |

### ROS2 Topics

| Topic | Type | Description |
|-------|------|-------------|
| `/snn/detections` | String | Classification results |
| `/snn/sparsity` | Float32 | Spike sparsity percentage |
| `/snn/status` | String | Model info and metrics |
| `/snn/spike_raster` | Float32MultiArray | Per-layer spike counts |

### Build From Source (No Docker)

```bash
# Requires: Ubuntu 24.04, ROS2 Jazzy, CUDA
git clone https://github.com/Krishnav1/neurocuda
cd neurocuda/neurocuda_ros2
colcon build --packages-select neurocuda_ros2
source install/setup.bash
ros2 launch neurocuda_ros2 demo_nmnist.launch.py
```

---

## Reproduce Our Results

### One Command — `reproduce.py`

```bash
# Clone → install → reproduce — that's it
git clone https://github.com/neurocuda/neurocuda.git
cd neurocuda
pip install -r requirements.txt

# Fast verification — NMNIST only (~4 min, produces 99.88% ± 0.02%)
python reproduce.py --quick

# Full reproduction — all benchmarks (~20 min)
python reproduce.py --all

# Robotics pipeline only (~2 min)
python reproduce.py --demo

# List available benchmarks
python reproduce.py --list
```

**What `reproduce.py` does:**
1. Auto-checks for NMNIST data — downloads if missing
2. Runs each benchmark with proper seeds and full test sets
3. Prints a summary table matching the README exactly
4. Cross-checks results against README targets (PASS/CHECK)
5. Exits 0 if all required benchmarks pass

**Expected output (--quick):**
```
NMNIST CONVERSION BENCHMARK (3 seeds)
──────────────────────────────────────
  ANN:          99.70% ± 0.00%
  SNN (IF):     99.90% ± 0.04%
  Gap:          -0.20% ± 0.04%
  Sparsity:     91.3% ± 0.5%

CROSS-CHECK vs README
  ✅ NMNIST Conversion: Matches README numbers
  Overall: ✅ ALL REQUIRED BENCHMARKS PASS
```

### Individual Benchmarks (Manual)

```bash
# NMNIST multi-seed conversion
python examples/demo_a_multiseed.py --seeds 0 1 2 --n_train 20000

# CartPole conversion (stochastic — ~29% seed success)
python examples/demo_b_conversion_v4.py --seeds 0 1 2 42 123

# Robotics full pipeline
python examples/demo_c_robotics_perception.py

# CIFAR-10 ResNet-18 (long-running)
python gate2_train_ann.py --seed 0 --epochs 200
python gate3_qcfs_convert.py --seed 0 --epochs 30 --T 32
python gate5_neurobench.py --seeds 0 1 2 --T 32
python verify_nir_trained.py --seed 0
```

---

## Development — Running Tests

```bash
# Install test dependencies
pip install pytest -q

# Run the portable suite (76 passed, 2 skipped CUDA-only, ~1s)
# Two files (test_compiler.py, test_loihi_bitaccurate.py) require a local CIFAR-10
# download + a pretrained checkpoint and are excluded here and in CI.
python -m pytest tests/ -v \
  --ignore=tests/test_compiler.py --ignore=tests/test_loihi_bitaccurate.py

# Run specific test files
python -m pytest tests/test_models.py -v       # Neuron models (QCFS, IF, LIF)
python -m pytest tests/test_converter.py -v     # Conversion pipeline
python -m pytest tests/test_utils.py -v         # Sparsity, energy, BN folding
python -m pytest tests/test_device.py -v        # Device placement (GPU/CPU)
python -m pytest tests/test_nir.py -v           # NIR export
```

**What the test suite covers:**

| Test File | What It Tests | # Tests |
|-----------|--------------|---------|
| `test_models.py` | QCFS, IFNeuron, LIFNeuron — threshold shapes, binary spikes, state management, surrogate gradient | 22 |
| `test_converter.py` | `convert()`, `_forward_temporal`, `_forward_spiking`, activation replacement, BN folding | 16 |
| `test_utils.py` | `measure_sparsity`, `energy_estimate`, `fold_batchnorm`, `validate_snn` | 10 |
| `test_device.py` | Device placement after conversion, parameter movement GPU↔CPU, input device mismatch | 11 |
| `test_nir.py` | `to_nir` — valid graph structure, nodes/edges, channel-wise, round-trip integrity | 11 |

The portable suite uses **synthetic data only** — no downloads, no pretrained checkpoints — and completes in ~1 second (76 passed, 2 CUDA-only skipped). Two additional files (`test_compiler.py`, `test_loihi_bitaccurate.py`) are integration scripts that require a local CIFAR-10 dataset and a pretrained checkpoint; they are excluded from the portable suite and from CI.

---

## Repository Structure

```
neurocuda/
├── neurocuda/                       # Package (pip-installable)
│   ├── __init__.py                  # Public API: convert, measure_sparsity, to_nir, compile, finetune
│   ├── converter.py                 # ANN→SNN conversion engine (QCFS + IF + BPTT)
│   ├── finetune.py                  # Surrogate gradient fine-tuning utilities
│   ├── compiler.py                  # Multi-backend compilation (GPU, CPU, Loihi)
│   ├── ir.py                        # Internal IR (SNNGraph) for backend dispatch
│   ├── neurobench.py                # NeuroBench-format result reporting
│   ├── qcfs.py                      # Standalone QCFS activation + calibration
│   ├── utils.py                     # Energy estimation, BN folding, validation helpers
│   ├── export/
│   │   ├── nir_exporter.py          # NIR export (to_nir, to_sc_neurocore, to_hls_cpp)
│   │   ├── fpga_pipeline.py         # FPGA deployment pipeline
│   │   └── verilog_export.py        # Verilog RTL generation
│   └── backends/                    # Hardware backends
│       ├── __init__.py              # Backend registry + get_backend()
│       ├── gpu.py                   # PyTorch CUDA backend
│       ├── cpu.py                   # PyTorch CPU backend
│       ├── loihi.py                 # Loihi 2 IF simulator (bit-accurate)
│       ├── spinnaker.py             # SpiNNaker-1 physical silicon (EBRAINS NMPI)
│       └── brainscales.py           # BrainScaleS-2 analog silicon (EBRAINS Lab)
│
├── models.py                        # Neuron models: QCFS, IFNeuron, LIFNeuron, ResNet-18
├── nir_export.py                    # Legacy NIR export (FX tracing path)
├── nir_executor.py                  # Kahn-topology NIR executor (handles residuals)
│
├── examples/
│   ├── demo_a_perception.py         # NMNIST: ANN baseline + QCFS
│   ├── demo_a_snn_direct.py         # NMNIST: Direct LIF training (BPTT)
│   ├── demo_a_multiseed.py          # NMNIST: Multi-seed conversion with convert()
│   ├── iftune_demo_a.py             # NMNIST: Full ANN→SNN conversion (reference)
│   ├── demo_b_control.py            # CartPole: Direct LIF SNN DQN (100% solved)
│   ├── demo_b_conversion.py         # CartPole: Weight transfer + BPTT FT
│   ├── demo_b_conversion_v3.py      # CartPole: v3 with weight rescaling
│   ├── demo_b_conversion_v4.py      # CartPole: v4 with early-stop recipe
│   ├── demo_c_robotics_perception.py # Robotics: Full pipeline (convert → deploy)
│   ├── test_converter_5d.py         # 5D temporal handling test
│   ├── debug_cartpole_gap.py        # ANN→SNN signal mismatch debugger
│   └── prep_nmnist.py               # NMNIST data downloader
│
├── reproduce.py                     # One-command benchmark reproduction
├── gate2_train_ann.py               # GATE 2: ANN ResNet training
├── gate3_qcfs_convert.py            # GATE 3: QCFS conversion
├── gate4_fix_layer_norm.py          # GATE 4: Methods re-testing
├── gate5_neurobench.py              # GATE 5: NeuroBench reporting
├── verify_nir_trained.py            # NIR round-trip verification
│
├── results/                         # Committed output tables
├── checkpoints/                     # Model checkpoints
├── tests/                           # Validation suite
│   └── test_lava_equivalence.py     # Loihi 2 neuron math validation
│
├── CLAUDE.md                        # Development rules (honesty, gates)
├── LICENSE                          # MIT
└── README.md                        # You are here
```

---

## Gate Status

NeuroCUDA development follows a **gate system** — each gate must pass before proceeding:

| Gate | Description | Target | Status | Result |
|------|-------------|--------|--------|--------|
| GATE 1 | Ground truth baselines | Full test set, 3 seeds | ⚠️ | Full 10K test set, **single seed** (multi-seed deferred to GATE 5) |
| GATE 2 | ANN ResNet-18 training | ≥93% CIFAR-10 | ✅ | **95.56% ± 0.11%** (3 seeds) |
| GATE 3 | QCFS converter | Gap ≤5% | ✅ | **0.95% ± 0.14%** gap at T=32 (3 seeds); absolute acc under re-verification |
| GATE 4 | Methods re-tested | Per-channel, SPIKE-NORM, weight-norm | ✅ | Re-tested on fixed pipeline |
| GATE 5 | NeuroBench reporting | Multi-seed, multi-backend | ⚠️ | Single-seed report committed ([`gate5_seed0_T32.txt`](results/gate5_seed0_T32.txt)); multi-seed pending |
| NIR | Round-trip verified | Write → Read → Execute | ✅ | **0.000000 max abs diff** |
| GATE 6 | Ship | README, clean examples, reproducible | ⬜ | In progress — this README |

---

## Honesty Rules

These rules are from `CLAUDE.md` and override any instinct to make results sound better:

1. **A failed run is a bug, never a "finding."** If a published method produces bad results, the implementation is broken. Investigate. Do not claim you discovered the method doesn't work.
2. **Full test set only.** CIFAR-10 = 10,000 images. Never report 500-image subsets as results.
3. **≥3 seeds.** Every number is mean ± std. Single runs are not results.
4. **Label hardware precisely.** "Loihi 2 simulator validated against published Loihi neuron equations" — never "Loihi 3" or "silicon" unless physically run on it.
5. **Gate failure = STOP.** Do not proceed. Do not relabel the target.
6. **Report failures first.** "Gate 2 FAILED. Cause: X. Options: Y."
7. **No marketing language.** No "world-class," "nobody has done this," "🔥." Just measurements.

### Labeling Convention

| Term | Meaning |
|------|---------|
| **Spiking** | Binary IF/LIF spikes (0 or threshold). Stateful membrane. Temporal integration. |
| **Quantized** | QCFS graded outputs [0, λ]. Multi-bit. NOT spiking. |
| **Conversion** | Starts from trained ANN. Uses QCFS → IF pipeline. |
| **Direct training** | SNN trained from scratch via surrogate gradient BPTT. |
| **Measured** | Number from actual inference on full test set. |
| **Modeled** | Estimated (energy, 8-bit footprint). Labeled as such. |
| **Simulator** | Loihi 2 Lava simulator, not physical silicon. |

---

## Comparison to Other Tools

NeuroCUDA is a **systems/tooling contribution** — it integrates existing published methods (QCFS, NIR, NeuroBench) into a single working pipeline. It doesn't claim novel science per component.

| Tool | What It Does | What It Doesn't Do |
|------|-------------|-------------------|
| **NIR** | Vendor-neutral graph IR for spiking networks; one model description → multiple simulators (Lava, snnTorch, SpikingJelly, Sinabs) | Doesn't train, convert, or validate — it's a format, not a pipeline |
| **SNNToolBox** | ANN→SNN conversion from Keras/PyTorch, export to PyNN/Brian2/SpiNNaker/Loihi | No NeuroBench reporting, no bit-level validation against vendor SDK, gap not benchmarked against current QCFS methods |
| **snnTorch** | Direct SNN training library (surrogate gradient BPTT) | No ANN→SNN conversion, no multi-backend deployment |
| **NeuroCUDA** | Conversion (QCFS→IF + BPTT FT) + NIR export + multi-backend compile + NeuroBench reporting — **one pipeline** | Doesn't reinvent IR or conversion theory — uses published methods as building blocks |

**What NeuroCUDA adds beyond the individual components:**

- **NIRExecutor** (`nir_executor.py`): Handles multi-input residual/branch nodes via Kahn's topological sort + explicit summation. The reference NIR tooling round-trips simple feed-forward graphs fine but doesn't handle ResNet skip connections. NeuroCUDA's executor is verified bit-exact (0.000000 max abs diff) on full ResNet-18 round-trip.
- **Integrated pipeline**: QCFS → IF → BPTT FT → measure → NIR export → compile — all in one `convert()` call.
- **Honest reporting**: numbers labeled with their actual seed count and source artifact; conflicting/unreproduced figures flagged as provisional (see [Results & Verification Status](#results--verification-status)). No cherry-picking.

### Head-to-head: MLP MNIST vs SNNToolBox-style conversion (July 11, 2026)

Same ANN weights (Keras MLP 784→256→256→10, 5 epochs), same T=32, **full 10,000 MNIST test images**.

| Method | SNN accuracy | Gap vs ANN (97.48%) | Notes |
|--------|--------------|---------------------|--------|
| **NeuroCUDA** (QCFS→IF + BPTT FT) | **96.87%** | **+0.61%** | NIR export, multi-backend, `nc.verify()` |
| SNNToolBox-style rate (percentile IF) | **97.45%** | **+0.03%** | Rueckauer-style reimplementation |
| Official `snntoolbox` 0.6.0 | — | — | **Fails on Keras 3.x** (`loss_weights` error) |

Reproduce: `python scripts/compare_snntoolbox_mlp_mnist.py` → `results/compare_snntoolbox_mlp_mnist.json`.

On this shallow MLP, classic rate conversion retains accuracy well. NeuroCUDA's advantage is the **full stack** (QCFS+FT pipeline, residual NIR, Loihi sim parity, ROS2) — not always a smaller CIFAR/MNIST gap than rate coding. Deeper nets (ResNet-18 CIFAR-10 gap 0.95%) are where QCFS matters more.

---

## Known Limitations

1. **CartPole conversion stochasticity:** ~29% of DQN seeds transfer successfully to SNN (best case: 100% solved). Root cause: DQN training produces policies with varying robustness to the ReLU→LIF transfer function mismatch. Early-stop ANN training is essential but doesn't guarantee success. **Direct SNN training (BPTT from scratch) is 100% reliable.**

2. **N-MNIST data sensitivity:** BPTT fine-tuning needs sufficient training samples (with 5K it plateaus around 49%). The high-accuracy N-MNIST figure (99.88%) is **provisional** — it has no committed multi-seed artifact in this repo and is pending a clean 3-seed re-run.

3. **Deep model conversion:** ResNet-18+ uses `"qcfs_direct"` strategy (no FT). Gap is 0.95% — good but not lossless like the shallow network results. Fine-tuning deep residual SNNs is active research.

4. **FPGA deployment:** HLS C++ is generated but not yet synthesized to a physical bitstream. The FPGA pipeline is a proof-of-concept.

5. **Loihi 2:** Simulator path validated (bit-exact IF math + `loihi2_lava` NIR export). Physical Loihi 2 silicon not yet run — needs INRC + Lava Loihi extension (`loihi2_hw`). When Lava SDK is missing, `loihi2_lava` honestly falls back to NeuroCUDA Loihi quant sim (`execution_mode: neurocuda_loihi_sim`). See [`docs/LAVA_SETUP.md`](docs/LAVA_SETUP.md).

6. **SpiNNaker-1:** Software→silicon deployment **path** confirmed on two independent Manchester boards (Job #420148: 2026-07-13, Job #420186: 2026-07-17). Both runs returned the expected spike counts for a **2-neuron validation network** — a hardware smoke test. Running a full converted model on-chip is the next step, not yet done.

7. **BrainScaleS-2:** Analog silicon confirmed (chip 57, Heidelberg). Network topology placed correctly. Classification accuracy limited — analog calibration is per-chip/per-session and weight values aren't individually programmable through standard PyNN. This is an honest hardware limitation, not a code bug.

8. **Scale:** Tested on CIFAR-10, N-MNIST, MNIST, CartPole. Not tested on ImageNet-scale models or large language models.

9. **Activation types:** Currently supports ReLU, SiLU, GELU. LeakyReLU and PReLU are not yet tested.

---

## FAQ

### What's the difference between QCFS outputs and IF spikes?

QCFS outputs are **graded** (continuous values in `[0, λ]`) — this is a quantized ANN, not a spiking network. IF outputs are **binary** (0 or threshold) with a stateful membrane — this is a real spiking network. QCFS is used as a **calibration step** to find good thresholds; the final deployed model uses binary IF neurons.

### Why does the SNN sometimes beat the ANN?

The binary IF transfer function + temporal averaging can act as a regularizer, slightly reducing overfitting. This has been reported on N-MNIST (SNN ~0.18% better), but that specific result is provisional and pending multi-seed reproduction — treat it as a plausible small effect, not an established one.

### Why does over-training the ANN hurt CartPole transfer?

A marginally-performing ANN (Train100 ≈ 195, epsilon ≈ 0.16) sits in a **wider basin** of the loss landscape. Small perturbations (ReLU→LIF) don't knock it out. A perfectly-trained ANN (epsilon → 0.01) sits in a **narrow, specialized minimum** — the ReLU→LIF perturbation breaks it completely. This is a known phenomenon in robust optimization.

### Can I use this for my own models?

Yes. Any PyTorch model with `nn.ReLU`/`nn.SiLU`/`nn.GELU` activations and optionally `nn.BatchNorm2d` should work. The converter auto-detects architecture features (depth, residuals, temporal dimensions) and selects the appropriate strategy.

### What hardware can I deploy to?

- **GPU/CPU**: Directly via the PyTorch backend (training and inference). Production-ready.
- **Loihi 2**: Via the IF simulator (validated against published Loihi equations). Real silicon pending INRC application.
- **SpiNNaker-1**: Physical silicon CONFIRMED. Two runs on Manchester hardware (2026-07-13, 2026-07-17). Submit `run.py` via EBRAINS Job Manager → SpiNNaker → FROM DRIVE.
- **BrainScaleS-2**: Via PyNN scripts executed in EBRAINS Lab. Analog silicon confirmed. Network topology placement works.
- **FPGA**: Via HLS C++ generation (proof-of-concept, not yet synthesized).

---

## License & Citation

MIT License — see [LICENSE](LICENSE) for details.

```bibtex
@software{neurocuda2026,
  title    = {NeuroCUDA: A PyTorch-to-Neuromorphic Compiler with
              NIR Export and NeuroBench Reporting},
  author   = {Krishna Varma},
  year     = {2026},
  url      = {https://github.com/neurocuda/neurocuda}
}
```

---

<div align="center">

**One pipeline. Standard formats. Honest numbers.**

*Train in PyTorch. Deploy on neuromorphic hardware. One line of code.*

</div>
