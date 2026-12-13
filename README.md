# NeuroCUDA

**An experimental Python toolkit that converts trained PyTorch models to spiking neural networks (SNNs) and runs them on software backends (GPU, CPU, and an in-house Loihi-style fixed-point simulator), with experimental script/code generators for SpiNNaker, BrainScaleS-2, Loihi 2 (Lava) and FPGA.**

> **Project status (documentation audit against commit `6f575b3`, 2026-12-13).**
> - The available evidence shows NeuroCUDA running converted models **in software only**: GPU/CPU PyTorch backends and an in-house Loihi-style fixed-point simulator.
> - The SpiNNaker, BrainScaleS-2, Loihi 2 (Lava / hardware) and FPGA paths generate scripts or code. The available evidence does not show any of them executing a NeuroCUDA-converted model end to end.
> - **End-to-end execution of a NeuroCUDA-converted model on any neuromorphic chip has not been demonstrated by the available evidence.**
> - The accuracy figures below are **historical records**, not validated benchmarks. Evaluation quality varies across experiments. Some records report the full 10,000-image test set; others used test subsets (2,000 or 768 images). Most are single-seed. Several selected checkpoints, epochs or timesteps on the test set. Some lack provenance: the producing script or checkpoint is not in the repository. Each row of the results table states which of these applies.
> - **Installation:** use the source tree (see [Installation](#installation)). The published PyPI release 0.2.0 predates this source tree, lacks several modules described here, and has a known import/dependency defect.
> - Re-measurement is planned (milestones NC-01C, NC-01E, NC-03). See [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md) and [results/LEDGER.md](results/LEDGER.md).

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org)
[![PyPI](https://img.shields.io/pypi/v/neurocuda?color=blue)](https://pypi.org/project/neurocuda/)
[![Tests](https://img.shields.io/badge/tests-76%20passed%2C%202%20skipped%20(portable%20CPU%20subset)-green)](tests/)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-yellow)](https://huggingface.co/Krishnav1234)
[![ROS2](https://img.shields.io/badge/ROS2-Jazzy-22314E?logo=ros)](https://docs.ros.org/en/jazzy/)
[![Docker](https://img.shields.io/badge/Docker-Dockerfile%20provided-2496ED?logo=docker)](Dockerfile)

---

## Table of Contents

- [What is NeuroCUDA?](#what-is-neurocuda)
- [Results and Verification Status](#results-and-verification-status)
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

You train a normal PyTorch model (an ANN with ReLU activations). NeuroCUDA converts it into a spiking neural network (SNN) built from integrate-and-fire (IF) neurons with a stateful membrane. You can then run the SNN on a software backend or export it towards neuromorphic targets.

```
Your PyTorch Model  →  neurocuda.convert()  →  Spiking SNN (IF neurons)
                                                    │
                    ┌───────────────┬───────────────┼───────────────┬───────────────┐
                    ▼               ▼               ▼               ▼               ▼
                GPU / CPU      Loihi-style      Loihi 2 (Lava)   SpiNNaker-1    BrainScaleS-2
               (software)      fixed-point       NIR export     PyNN script     PyNN script
                               simulator        [incomplete]   [incomplete]    [incomplete]
```

Status labels are defined in [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md).

### What "Spiking" Means Here

- **Graded spikes:** an IF neuron emits either 0 or `spike × threshold` (a per-layer or per-channel value). These are not unit-amplitude binary events.
- **Stateful membrane:** voltage accumulates over time, `v(t+1) = v(t) + input − spike·threshold` (soft reset).
- **Rate readout:** outputs are read as spike counts or rates accumulated over timesteps. Spike timing is not used to encode information.
- **Static inputs are a known limitation:** for static (non-temporal) inputs, the evaluation inside `convert()` currently runs the IF model for a single step per batch (NC-00 probe P4). See [Known Limitations](#known-limitations).
- **Sparsity:** sparsity is measured with `measure_sparsity()`. No verifiable physical energy measurements were found in the reviewed repository, so sparsity figures should not be read as energy savings.

### The Problem We Solve

ReLU (`max(0, x)`) and IF neurons have different transfer functions, so replacing one directly with the other usually loses a lot of accuracy. NeuroCUDA combines two published techniques to reduce that loss:

1. **QCFS calibration** (Bu et al., ICLR 2022) learns per-layer or per-channel thresholds that match each layer's activation range.
2. **BPTT fine-tuning** adapts weights to the IF dynamics using surrogate gradients.

How much accuracy is retained depends on the model, the dataset and the evaluation protocol. None of the historical figures below is a validated benchmark.

---

## Results and Verification Status

> **No result in this section is a validated benchmark.** Each row reports a value **as recorded** in a historical artifact or document, together with its source, the number of test images, the seeds and the selection method. Evidence classes and claim statuses are defined in [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md). Full provenance and SHA-256 hashes are in [results/LEDGER.md](results/LEDGER.md).

### ANN→SNN Conversion Accuracy (historical records)

| Model / task | Value as recorded | Source | Test images | Seeds | Selection | Status |
|---|---|---|---|---|---|---|
| ResNet-18 / CIFAR-10, ANN | 95.56% ± 0.11% | header of [results/gate3_results.md](results/gate3_results.md); the producing script `gate2_train_ann.py` is not in the repository | not recorded | 3 (as stated) | not recorded | UNVERIFIED |
| ResNet-18 / CIFAR-10, SNN | 94.61% ± 0.14% | derived, not measured: 95.56 − 0.95 (mean gap in [results/gate3_results.md](results/gate3_results.md)). The ± 0.14 is the standard deviation of the gap, not of an accuracy. | — | — | gap taken at the best of four T values, each evaluated on the test set ([gate3_qcfs_convert.py](gate3_qcfs_convert.py)) | UNVERIFIED (historical derived figure) |
| ResNet-18 / CIFAR-10, SNN, separate run | 87.34% (T=32) | [results/gate5_seed0_T32.txt](results/gate5_seed0_T32.txt) | 10,000 (as recorded) | 1 | — | observed single run; checkpoint provenance uncertain; not a benchmark |
| CNN / N-MNIST | ANN 99.70%, SNN 99.88% ± 0.02% | no committed output; produced by [reproduce.py](reproduce.py) / [examples/demo_a_multiseed.py](examples/demo_a_multiseed.py) | 2,000 (script default) | 3 runs sharing one ANN | best epoch chosen on the test subset | UNVERIFIED; likely optimistic |
| MLP / MNIST | SNN 97.4% (ANN 97.8%) | no committed output (earlier README and CLAUDE.md) | not recorded | 1 | not recorded | CONFLICTING (see next rows) |
| MLP / MNIST, other records | SNN 96.87% (ANN 97.48%) | [results/compare_snntoolbox_mlp_mnist.json](results/compare_snntoolbox_mlp_mnist.json) | 10,000 | 1 | conversion path uses the test set for checkpoint selection | observed, 1 seed |
| MLP / MNIST, other records | 96.72% (GPU/CPU), 96.69% (Loihi-style sim) | [results/lava_gate_l2.json](results/lava_gate_l2.json) | 10,000 | 1 | — | observed (software / simulated), 1 seed |
| StrongCNN / CIFAR-10 | ANN 80.4%, SNN 74.3% (T=64) | [examples/final_results.json](examples/final_results.json), [results/ground_truth.md](results/ground_truth.md) | 9,984 (drop_last; files say "full 10K") | 1 | fine-tune evaluated on the test set | UNVERIFIED |
| SEW-ResNet / CIFAR-10 (direct SNN training) | 67.7% | [examples/sew_results.json](examples/sew_results.json) (`best_val`, `T_train`: 4) | 9,984 | 1 | best epoch on the test set | UNVERIFIED |
| ResNet (resnet_pipeline) / CIFAR-10 | ANN 92.1%, SNN 70.1% | [examples/resnet_results.json](examples/resnet_results.json) | 768 | 1 | — | UNVERIFIED |

No validated ResNet-18 SNN accuracy currently exists. The 94.61% figure is kept above only as a historical derived figure. The 87.34% single run does not replace it as a headline.

### Control — Reinforcement Learning (historical records)

| Model / task | Value as recorded | Source | Seeds | Status |
|---|---|---|---|---|
| LIF SNN, direct training / CartPole-v1 | "100% solved", 68.5% sparsity | hub card only. The export script returns these two numbers as hard-coded constants without evaluating ([scripts/export_hub_models.py](scripts/export_hub_models.py)). | not recorded | UNVERIFIED (not measured by the export path) |
| ANN→SNN conversion / CartPole-v1 | best seed "100% solved"; mean 19% ± 26% | no committed output. The earlier README says 5 seeds; the hub registry says 7. | conflicting | UNVERIFIED |

The earlier observation that early-stopping the ANN helps CartPole transfer is a **hypothesis**, not an established finding. No committed artifact supports it.

### Backend Status

| Backend | Status | Evidence class | Notes |
|---|---|---|---|
| GPU (PyTorch) | experimental | software, locally tested | `compile()` does not forward `T` to the backend (P1). Falls back to CPU silently if CUDA is absent. |
| CPU (PyTorch) | experimental | software, locally tested | The earlier "0 / 256K spike deviation" claim has no source and is withdrawn. |
| Loihi-style fixed-point simulator (`loihi`) | experimental, simulator only | simulated | The earlier "0 / 100K+ vs published Loihi equations" test compares the implementation with a re-implementation of the same equations. It is not a comparison against Intel Lava or Loihi hardware. Compiling mutates the caller's weights (P2). |
| Loihi 2 via Lava (`loihi2_lava`) | incomplete | simulated (fallback) | No execution with Lava is demonstrated by the available evidence. Without Lava the backend falls back to the in-house simulator (`execution_mode: neurocuda_loihi_sim`). |
| Loihi 2 hardware (`loihi2_hw`) | incomplete; not hardware verified | none | No physical Loihi execution is demonstrated by the available evidence. |
| SpiNNaker-1 (`spinnaker`) | script generation incomplete; converted-model hardware execution not demonstrated | see below | The generated PyNN script is not functionally equivalent to the converted model (P8). |
| BrainScaleS-2 (`brainscales2`) | incomplete; not hardware verified | unverified | The generated script contains unsubstituted weight placeholders (P9). The earlier "chip 57" deployment claim has no retained evidence. |
| FPGA (RTL / HLS) | incomplete / experimental | none | The RTL has no synapses. The HDL step in [results/fpga_validation.json](results/fpga_validation.json) recorded an error. HLS generation needs the external `sc_neurocore` package. No synthesis report or bitstream was found in the repository. |

The full classification is in [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md).

### SpiNNaker-1 Access Test (reported; raw evidence not in repository)

A repository record, [`rEPORT 1/job420186_result.txt`](rEPORT%201/job420186_result.txt), reports that a small **hand-written** PyNN test network ran on SpiNNaker-1 at the University of Manchester. The record is a typed summary, not a raw job log. The network had **two spike-source inputs and two output neurons** (IF_curr_exp), connected one-to-one with weight 5.0.

| Job | Date | Reported output | Artifact in this repository |
|---|---|---|---|
| #420186 | 2026-07-17 | output neuron 0: 2 spikes; output neuron 1: 2 spikes | typed summary (above) |
| #420148 | 2026-07-13 | reported in the same summary as identical | none |

- The test network was **not** produced by the NeuroCUDA compiler.
- The script it names (`run.py`) is not in the repository.
- The original job logs were not available to the 2026-12 documentation review.
- **End-to-end execution of a NeuroCUDA-converted model on SpiNNaker-1 has not been demonstrated by the available evidence.**

NeuroCUDA's `spinnaker` backend currently generates a PyNN script that ignores the input data and drops biases, thresholds and convolutional layers. Making that path functionally equivalent and testing it on hardware is planned in milestones NC-02A and NC-02B.

### BrainScaleS-2

Earlier documentation described a "138-neuron SNN deployed to chip 57" on 2026-06-28. No log, script output or other evidence of that run is in the repository, so the claim is **UNVERIFIED**. The current `brainscales2` backend generates a script that cannot run as written, because of unsubstituted weight placeholders (NC-00 probe P9).

### Energy

**No verifiable physical energy measurements were found in the reviewed repository.** `energy_estimate()` and `reproduce.py` compute **analytical estimates** from operation or parameter counts and published per-operation constants.

The previously published robotics-pipeline energy figures are **withdrawn**. These were "49% reduction vs ANN", 15.74 / 0.93 / 16.67 mJ and 13.02 µJ, and they were labelled "Measured". The 49% figure came from an incorrect formula: the SNN cost included a dense term, and the "saving" was computed against ANN + SNN instead of against the ANN ([reproduce.py](reproduce.py), function computing `energy_saving`). Under that formula the SNN estimate was actually *higher* than the ANN estimate.

Corrected estimates will be produced only after the formula is fixed (NC-01C). They will still be estimates, not hardware measurements (NC-04). The withdrawn figures are listed in [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md).

---

## Installation

### Recommended: Install from Source

This README describes the **source tree**. Install from it:

```bash
git clone https://github.com/Krishnav1/neurocuda.git
cd neurocuda
pip install -e .[all]     # [all] includes snntorch, which the package currently imports at load time
```

No cross-platform installation testing is documented in the repository. The 2026-12 audit environment was CPU-only Linux with Python 3.12. If `import neurocuda` fails, check that `snntorch` is installed (see [Requirements](#requirements)).

### PyPI Release 0.2.0 (not recommended)

```bash
pip install neurocuda        # the only PyPI release at the 2026-12 audit was 0.2.0, which differs from this source tree
```

> **Known limitations of PyPI 0.2.0 (June 2026):**
> - It predates this README and the current source tree.
> - It lacks several modules described here (`hub`, `verify`, the SpiNNaker, BrainScaleS-2 and Lava backends).
> - It declares no `snntorch` dependency, but `import neurocuda` requires it, so a plain `pip install neurocuda` gives a package that fails at import.
> - It installs a top-level `models.py` module.
>
> A corrected release is planned (NC-01B). Until then, use the source installation above.

### Requirements

- **Python** ≥ 3.10
- **PyTorch** ≥ 2.0 (CUDA optional)
- **numpy** ≥ 1.24
- **snntorch**: currently **required**. `import neurocuda` fails without it (a packaging defect, tracked for NC-01B).

Optional (installed with `[all]`):
- `nir`, `nirtorch`: NIR export
- `neurobench`: NeuroBench reporting
- `gymnasium`: RL demos (CartPole)
- `tonic`, `torchvision`: data loading

### Verify Installation

```bash
python -c "import neurocuda; print(neurocuda.list_backends())"
```

> **Note:** `list_backends()` currently reports `is_simulator: False` and `hardware_type: 'physical_silicon'` for the `spinnaker` and `brainscales2` backends. It also describes the `loihi` backend as "bit-accurate". These strings are backend metadata, not evidence of hardware execution. Correcting them is tracked for NC-01D.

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

# 2. Convert
snn_model, stats = nc.convert(
    ann_model,
    train_loader,               # Calibration / fine-tuning data
    test_loader=val_loader,     # WARNING: used for checkpoint selection, so pass a validation split, not your test set
    qcfs_epochs=5,               # QCFS calibration epochs
    if_epochs=5,                 # IF fine-tuning epochs
    strategy="qcfs_if_ft",       # "qcfs_if_ft" or "qcfs_direct"
    channel_wise=True,           # Per-channel thresholds (CS-QCFS)
)

print(f"SNN accuracy (on the loader passed as test_loader): {stats['if_accuracy']:.2f}%")
print(f"Thresholds: {len(stats['thresholds'])} layers")

# 3. Measure sparsity
sparsity, spikes, total_acts, layer_data = nc.measure_sparsity(snn_model, test_loader)
print(f"Sparsity: {sparsity:.1f}% ({spikes:,} non-zero / {total_acts:,} activations)")

# 4. Export to NeuroCUDA's dict-based graph format (experimental; see API Reference)
nir_graph = nc.to_nir(snn_model, T=16, model_name="my_snn")

# 5. Run on a software backend
result = nc.compile(snn_model, target="cpu")   # note: compile() does not currently forward T (P1)
output = result["backend"].run(result["compiled_model"], input_data)

# 6. Experimental: generate a SpiNNaker PyNN script.
#    The generated script is NOT functionally equivalent to the converted model (P8).
#    Do not treat its output as a hardware result.
from neurocuda.backends import get_backend
backend = get_backend("spinnaker")
compiled = backend.compile(snn_model, T=64)
backend.export_script(compiled, "deploy_spinnaker.py")
```

### Choosing the Right Strategy

| Strategy | When to Use | What It Does |
|----------|-------------|--------------|
| `"qcfs_if_ft"` | Shallow models | QCFS calibrate → IF replace → BPTT fine-tune |
| `"qcfs_direct"` | Deep residual models | QCFS calibrate → IF replace (no fine-tune) |
| `"auto"` (default) | Let NeuroCUDA decide | Chooses by model depth and detected residual blocks (detection relies on a `shortcut` attribute) |

---

## The Conversion Pipeline

NeuroCUDA's pipeline has two stages:

```
Trained ANN (ReLU activations, BatchNorm)
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 1: QCFS Calibration                                    │
│  • Replace ReLU → QCFS (quantization-clip-floor-shift)      │
│  • QCFS has learnable per-channel thresholds (λ)            │
│  • QCFS is piecewise constant; training uses a straight-    │
│    through estimator (models.QCFS). neurocuda/qcfs.py's     │
│    standalone QCFS currently has no STE (P12).              │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ Stage 2: IF Replace + BPTT Fine-Tune                         │
│  Step 2a: BN fold — exact only for an adjacent              │
│           Conv2d → BatchNorm2d pair                          │
│  Step 2b: IF replace — thresholds transferred from QCFS     │
│           (known transfer-alignment defect, P5)             │
│  Step 2c: BPTT fine-tune with atan surrogate gradient       │
│           (for static inputs, currently 1 step per sample)  │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
Spiking SNN (software)
    • Graded IF spikes (0 or spike·threshold)
    • Stateful membrane: v(t+1) = v(t) + input − spike·threshold
```

### Why This Works

1. **QCFS calibration** learns thresholds by gradient descent, using a straight-through estimator.
2. **BPTT fine-tuning** lets gradients flow through the non-differentiable spike function via a surrogate gradient.
3. **Both stages together** are the published approach. How much accuracy NeuroCUDA retains is being re-measured. See [Results and Verification Status](#results-and-verification-status).

### What Doesn't Work (Honest)

Earlier versions of this README listed accuracy figures for failed configurations (for example "20.2%" for direct ReLU→IF and "49% on NMNIST" without enough fine-tuning data). They described the low results as a "data requirement, not a bug". No committed artifact supports those figures, so they are withdrawn. Under the project's own rules, a poor result is treated as a defect to investigate, not as a property of the method. Known defects are listed under [Known Limitations](#known-limitations).

---

## API Reference

### `neurocuda.convert(ann_model, train_loader, ...)`

Convert a trained ANN to a spiking neural network.

```python
snn_model, stats = nc.convert(
    ann_model,                    # Trained PyTorch model (ReLU modules)
    train_loader,                 # DataLoader for QCFS calibration & fine-tuning
    test_loader=None,             # DataLoader used for accuracy AND checkpoint selection (pass a validation split)
    qcfs_epochs=5,                # QCFS calibration epochs
    if_epochs=5,                  # IF fine-tuning epochs (BPTT + surrogate gradient)
    strategy="auto",              # "auto" | "qcfs_if_ft" | "qcfs_direct"
    channel_wise=True,            # Per-channel thresholds (CS-QCFS)
    device=None,                  # torch device. Auto-detected if None.
    verbose=True,                 # Print progress during conversion
)
```

**Returns:** `(snn_model, stats_dict)` where `stats_dict` contains:

| Key | Description |
|-----|-------------|
| `strategy` | Strategy used (`"qcfs_if_ft"` or `"qcfs_direct"`) |
| `channel_wise` | Whether per-channel thresholds were used |
| `qcfs_accuracy` | QCFS model accuracy on `test_loader` (if provided) |
| `if_accuracy` | Final SNN accuracy on `test_loader` (if provided) |
| `thresholds` | List of final per-channel threshold tensors |

> **Warning:** If `test_loader` is given, `convert()` uses it to choose the best fine-tuning checkpoint. An accuracy reported on that same loader is therefore optimistically biased. Pass a held-out validation split instead.

**`channel_wise=True` (CS-QCFS):** each output channel gets its own threshold.

**Model requirements and current limitations:**
- Activations must be separate, non-shared `nn.ReLU()` modules. Functional calls (`torch.relu`) are not replaced (P7), and a ReLU module reused in several places becomes one shared stateful IF neuron (P6). `nn.SiLU()`/`nn.GELU()` are replaced by ReLU-like QCFS/IF units, so their behaviour is not preserved.
- BatchNorm folding is exact only for an adjacent `Conv2d → BatchNorm2d` pair.
- Both 4D `(B,C,H,W)` and 5D `(B,T,C,H,W)` input models are handled.
- Residual blocks are detected only through a `shortcut` attribute. Other skip-connection patterns are not supported, and the exporters do not preserve residual additions.

### `neurocuda.measure_sparsity(snn_model, dataloader, ...)`

Measure IF/LIF activation sparsity, i.e. the fraction of neuron outputs that are zero.

```python
sparsity, nonzero, total_acts, layer_data = nc.measure_sparsity(
    snn_model,
    dataloader,
    device=None,
    max_batches=None,     # Limit batches (None = full dataloader)
)
```

**Returns:**
- `sparsity`: overall sparsity percentage (0-100)
- `nonzero`: number of non-zero outputs
- `total_acts`: total possible activations
- `layer_data`: per-layer dict with `{"nonzero", "total"}` for each IF/LIF layer

Sparsity is an activity statistic. It is not an energy measurement.

### `neurocuda.to_nir(snn_model, T=16, model_name=...)`

Export an SNN to NeuroCUDA's **dict-based** graph description, modelled on NIR (Neuromorphic Intermediate Representation).

```python
nir_graph = nc.to_nir(
    snn_model,
    T=16,                           # Number of timesteps
    model_name="my_snn",            # Name in the graph
)
```

- This dict export is **experimental**. It drops BatchNorm and residual structure (a ResNet-18 exports as a linear chain), and it fails for LIF models (P11).
- An official `nir.NIRGraph` export for Linear + IF/LIF MLPs is available in `neurocuda/backends/nir_bridge.py`, and its round trip has been tested locally.
- No NIR export from NeuroCUDA has yet been run on Loihi 2, SpiNNaker or FPGA hardware.

### `neurocuda.compile(snn_model, target="gpu", ...)`

Compile an SNN for a backend.

```python
result = nc.compile(
    snn_model,
    target="cpu",                   # "gpu" | "cpu" | "loihi" | "loihi2_lava" | "loihi2_hw" | "spinnaker" | "brainscales2"
    T=16,                           # Currently NOT forwarded to the backend (P1)
)
# result = {"compiled_model": ..., "backend": ..., "metadata": ...}
output = result["backend"].run(result["compiled_model"], input_data)
```

`calibrate` and `percentile` are currently ignored as well (P1). For the `loihi` target, compiling modifies the weights of the model you pass in (P2).

### `neurocuda.verify(snn_model, test_loader, ...)`

Cross-backend accuracy comparison across NeuroCUDA's **software** backends (the "GATE L2" check).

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

See [`docs/LAVA_SETUP.md`](docs/LAVA_SETUP.md) for Lava SDK setup. When Lava is unavailable, `loihi2_lava` exports the model and runs it on NeuroCUDA's own Loihi-style simulator (`execution_mode: neurocuda_loihi_sim`). The committed [results/lava_gate_l2.json](results/lava_gate_l2.json) was produced in that fallback mode, so it is a software-simulation result, not a Lava or Loihi result.

### `neurocuda.finetune(snn_model, train_loader, epochs=3, ...)`

Standalone surrogate-gradient fine-tuning for an existing SNN.

```python
snn_model = nc.finetune(
    snn_model,
    train_loader,
    epochs=3,
    device="cuda",          # default is "cuda"; pass "cpu" on machines without CUDA
    lr_schedule=None,
)
```

> **Known defect:** `finetune()` currently fails on converted IF models with "RuntimeError: Trying to backward through the graph a second time" (P13). Fixing it is tracked for NC-01D.

### `neurocuda.list_backends()`

List registered backends and their metadata.

```python
nc.list_backends()
# → list of dicts with 'name', 'description', 'is_simulator', 'hardware_type'
```

The metadata currently overstates hardware status for `spinnaker`, `brainscales2` and `loihi` (see [Verify Installation](#verify-installation)).

---

## Model Hub — Pre-Converted Spiking Models

The hub registry lists pre-converted models. Model cards and weights may have been uploaded to HuggingFace, but this documentation review could not independently confirm the HuggingFace contents. The card text is historical; see [scripts/hub_models/NOTICE.md](scripts/hub_models/NOTICE.md).

```python
import neurocuda as nc

print(nc.hub.list())
snn, info = nc.hub.load("neurocuda/cnn-nmnist-snn")
```

### Available Models

The accuracy column repeats each card's recorded figure. None of these figures is validated (see [Results and Verification Status](#results-and-verification-status)).

| Model | Task | Recorded figure (card) | Evidence notes | Loadable with `hub.load()` |
|-------|------|------------------------|----------------|----------------------------|
| `cnn-nmnist-snn` | N-MNIST | 99.88% ± 0.02% | 2,000 test images, test-selected; card's "full test set, ≥3 seeds" wording is incorrect | per registry |
| `robotics-perception-snn` | N-MNIST (robotics demo) | 99.95% | single run, 2,000 test images; card's "49% energy reduction" withdrawn | per registry |
| `resnet18-cifar10-snn` | CIFAR-10 | 94.61% ± 0.14% | historical derived figure, not measured | **no** (raises `NotImplementedError`) |
| `mlp-mnist-snn` | MNIST | 97.4% | conflicting records (96.87 / 96.72 / 96.69) | per registry |
| `lif-dqn-cartpole-snn` | CartPole | "100% solved" | hard-coded in the export script, not measured | per registry |
| `dqn-cartpole-snn` | CartPole | best "100%"; mean 19% ± 26% | no committed output; seed count conflicting | per registry |
| `strongcnn-cifar10-snn` | CIFAR-10 | 74.3% | 9,984 test images, 1 seed | **no** (raises `NotImplementedError`) |
| `sew-resnet-cifar10-snn` | CIFAR-10 | 67.7% | 9,984 test images, 1 seed, best epoch on test | **no** (raises `NotImplementedError`) |

"Per registry" means `hub.load()` attempts a download. Whether it succeeds depends on the HuggingFace contents, which were not verified here.

🔗 **HuggingFace**: [huggingface.co/Krishnav1234](https://huggingface.co/Krishnav1234)

### Hub API

```python
nc.hub.list()                    # List registered models
nc.hub.list(category="vision")   # Filter by category
nc.hub.list(status="production") # Filter by registry status label (labels are historical, not verification status)
nc.hub.search("robotics")        # Search models by keyword
nc.hub.info("model-name")        # Registry details (historical figures)
nc.hub.load("model-name")        # Attempt to load a model
nc.hub.categories()              # List model categories
```

---

## Examples

### Demo A: Perception (N-MNIST Event Camera)

Convert a CNN that classifies event-camera (N-MNIST) data.

```bash
# ANN baseline + QCFS calibration
python examples/demo_a_perception.py

# Direct SNN training from scratch (LIF + BPTT)
python examples/demo_a_snn_direct.py

# ANN→SNN conversion (full pipeline)
python examples/iftune_demo_a.py

# Multi-seed conversion (defaults to a 2,000-image test subset; see --n_test)
python examples/demo_a_multiseed.py --seeds 0 1 2 --n_train 20000
```

> The multi-seed demo evaluates on a 2,000-image subset by default and selects the best fine-tuning epoch on that same subset. The three "seeds" share one ANN checkpoint. Its output is not a full-test-set, independent-seed result.

### Demo B: Control (CartPole-v1)

Convert a DQN policy network to a spiking network.

```bash
# Direct LIF SNN training (BPTT from scratch)
python examples/demo_b_control.py

# Weight transfer + BPTT fine-tuning (stochastic)
python examples/demo_b_conversion.py

# v4: Early-stop ANN training + multi-seed
python examples/demo_b_conversion_v4.py --seeds 42 123 456
```

> **Hypothesis (unverified):** early-stopping ANN training may make CartPole conversion more likely to succeed. No committed artifact supports this yet. See [demo_b_conversion_v4.py](examples/demo_b_conversion_v4.py).

### Demo C: Robotics (Event Camera → SNN → Export)

```bash
python examples/demo_c_robotics_perception.py
```

This runs:
1. Load event-camera data (N-MNIST frames)
2. Build/load ANN
3. `neurocuda.convert()`: CS-QCFS + IF + BPTT
4. Measure sparsity
5. Compute an analytical energy **estimate**. The previously printed "49% reduction" comes from an incorrect formula and is withdrawn (see [Energy](#energy)).
6. Export the graph description

The demo evaluates on a 2,000-image test subset.

### Debugging Tools

```bash
# Diagnose ANN→SNN signal mismatch (traces Q values, action agreement)
python examples/debug_cartpole_gap.py

# Verify 5D temporal model handling
python examples/test_converter_5d.py
```

---

## ROS2 — Spiking Neural Networks for Robots

> **Frozen.** ROS2, Gazebo and Foxglove work is frozen and was **not assessed** in the 2026-12 documentation review. The `neurocuda_ros2` package and the Docker files remain in the repository. Figures in [neurocuda_ros2/README.md](neurocuda_ros2/README.md) are unverified.

```bash
# Start the Docker container (as defined in docker-compose.yml)
docker compose up -d
docker compose exec neurocuda bash

# Build and run
cd /workspace
colcon build --packages-select neurocuda_ros2
source install/setup.bash

# Run SNN inference node
ros2 run neurocuda_ros2 snn_infer --ros-args -p model:=cnn-nmnist-snn
```

### What's Inside the Docker Image

The image is defined in the [Dockerfile](Dockerfile): Ubuntu 24.04, with PyTorch and NeuroCUDA installed by `pip`, plus ROS2. Image size and CUDA/PyTorch versions are not pinned in the Dockerfile and were not measured in this review.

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
# Requires: Ubuntu 24.04, ROS2 Jazzy
git clone https://github.com/Krishnav1/neurocuda
cd neurocuda/neurocuda_ros2
colcon build --packages-select neurocuda_ros2
source install/setup.bash
ros2 launch neurocuda_ros2 demo_nmnist.launch.py
```

---

## Reproduce Our Results

### `reproduce.py`

```bash
git clone https://github.com/Krishnav1/neurocuda.git
cd neurocuda
pip install -r requirements.txt

# NMNIST conversion benchmark only
python reproduce.py --quick

# All benchmarks
python reproduce.py --all

# Robotics pipeline only
python reproduce.py --demo

# List available benchmarks
python reproduce.py --list
```

**What `reproduce.py` currently does, and its known limitations:**
1. Checks for NMNIST data and downloads it if missing.
2. Runs the NMNIST benchmark on a **2,000-image test subset** (`n_test=2000`), not the full test set. Its "seeds" share one ANN checkpoint, and the best fine-tuning epoch is selected on the test subset.
3. Prints a summary table and "cross-checks" the result against numbers copied from the earlier README. That check compares the script with its own previous output, so it is not independent verification.
4. Computes energy with the incorrect formula described under [Energy](#energy).

Making this script a full-test-set, held-out-selection, multi-seed benchmark is tracked for NC-01C.

### Individual Benchmarks (Manual)

```bash
# NMNIST multi-seed conversion (2,000-image test subset by default)
python examples/demo_a_multiseed.py --seeds 0 1 2 --n_train 20000

# CartPole conversion (stochastic)
python examples/demo_b_conversion_v4.py --seeds 0 1 2 42 123

# Robotics full pipeline
python examples/demo_c_robotics_perception.py

# CIFAR-10 ResNet-18 (long-running)
# NOTE: gate2_train_ann.py (ANN training) is NOT in this repository, and no checkpoint is committed.
python gate3_qcfs_convert.py --seed 0 --epochs 30 --T 32
python gate5_neurobench.py --seeds 0 1 2 --T 32
python verify_nir_trained.py --seed 0
```

---

## Development — Running Tests

```bash
# Install test dependencies
pip install pytest -q

# Portable test subset (CPU, no dataset needed)
python -m pytest tests/ -v \
    --ignore=tests/test_compiler.py \
    --ignore=tests/test_loihi_bitaccurate.py
```

Result in the 2026-12 documentation review (CPU-only Linux, Python 3.12): **76 passed, 2 skipped** (the skipped tests need CUDA).

`tests/test_compiler.py` and `tests/test_loihi_bitaccurate.py` load CIFAR-10 from a hard-coded local Windows path (`c:/neurocuda/data`). They fail at collection elsewhere, so they are excluded from the portable subset.

```bash
# Run specific test files
python -m pytest tests/test_models.py -v       # Neuron models (QCFS, IF, LIF)
python -m pytest tests/test_converter.py -v     # Conversion pipeline
python -m pytest tests/test_utils.py -v         # Sparsity, energy, BN folding
python -m pytest tests/test_device.py -v        # Device placement (GPU/CPU)
python -m pytest tests/test_nir.py -v           # NIR export
```

**Test files:**

| Test File | What It Tests |
|-----------|--------------|
| `test_models.py` | QCFS, IFNeuron, LIFNeuron: threshold shapes, spikes, state management, surrogate gradient |
| `test_converter.py` | `convert()`, temporal/spiking forward passes, activation replacement, BN folding |
| `test_utils.py` | `measure_sparsity`, `energy_estimate`, `fold_batchnorm`, `validate_snn` |
| `test_device.py` | Device placement after conversion, parameter movement, input device mismatch |
| `test_nir.py` | `to_nir`: graph structure, nodes/edges, channel-wise, round trip |
| `test_verify.py` | `verify()` cross-backend report (software backends) |
| `test_lava_equivalence.py` | Compares the IF implementation with a NumPy re-implementation of the same equations (not with Lava) |
| `test_lava_integration.py` | `loihi2_lava` backend behaviour (fallback mode when Lava is absent) |
| `test_compiler.py`, `test_loihi_bitaccurate.py` | Need a local CIFAR-10 copy at a hard-coded path (not portable) |

The portable tests use synthetic data. Passing them does not validate accuracy claims or hardware behaviour.

---

## Repository Structure

```
neurocuda/
├── neurocuda/                       # Package
│   ├── __init__.py                  # Public API: convert, measure_sparsity, to_nir, compile, finetune, verify
│   ├── converter.py                 # ANN→SNN conversion (QCFS + IF + BPTT)
│   ├── finetune.py                  # Surrogate gradient fine-tuning utilities
│   ├── compiler.py                  # Backend compilation
│   ├── hub.py                       # Model hub registry and loader
│   ├── verify.py                    # Cross-backend comparison (software backends)
│   ├── ir.py                        # Internal IR (SNNGraph)
│   ├── neurobench.py                # NeuroBench-format result reporting
│   ├── qcfs.py                      # Standalone QCFS activation + calibration (no STE; P12)
│   ├── utils.py                     # Energy estimation (analytical), BN folding, validation helpers
│   ├── export/
│   │   ├── nir_exporter.py          # Dict graph export (to_nir, to_sc_neurocore, to_hls_cpp)
│   │   ├── fpga_pipeline.py         # FPGA pipeline (experimental)
│   │   └── verilog_export.py        # Verilog RTL generation (incomplete)
│   └── backends/
│       ├── __init__.py              # Backend registry + get_backend()
│       ├── gpu.py                   # PyTorch CUDA backend
│       ├── cpu.py                   # PyTorch CPU backend
│       ├── loihi.py                 # Loihi-style fixed-point simulator (experimental)
│       ├── loihi2_lava.py           # Lava/NIR path (incomplete; falls back to loihi.py)
│       ├── lava_utils.py            # Lava helpers
│       ├── nir_bridge.py            # Official nir.NIRGraph export for Linear + IF/LIF
│       ├── spinnaker.py             # SpiNNaker PyNN script generator (incomplete)
│       └── brainscales.py           # BrainScaleS-2 PyNN script generator (incomplete)
│
├── models.py                        # Neuron models: QCFS, IFNeuron, LIFNeuron, ResNet-18
├── nir_export.py                    # Legacy NIR export (FX tracing path)
├── nir_executor.py                  # NIR executor (topological order, residual summation)
│
├── examples/                        # Demos (see Examples)
├── scripts/                         # Utility scripts; hub_models/ holds historical model cards
├── reproduce.py                     # Benchmark script (see limitations above)
├── gate3_qcfs_convert.py            # GATE 3: QCFS conversion
├── gate5_neurobench.py              # GATE 5: NeuroBench reporting
├── verify_nir_trained.py            # NIR round-trip check
│   (gate2_train_ann.py and gate4_fix_layer_norm.py, referenced by earlier docs, are NOT in the repository)
│
├── results/                         # Historical output records (see results/LEDGER.md)
├── rEPORT 1/                        # Typed summary of a SpiNNaker access test (see above)
├── tests/                           # Test suite
├── docs/                            # Documentation and historical planning documents
│
├── CLAUDE.md                        # Development rules (honesty, gates)
├── LICENSE                          # MIT
└── README.md                        # You are here
```

`checkpoints/` is git-ignored and not committed. No trained checkpoint behind any historical result is in the repository.

---

## Gate Status

NeuroCUDA development follows a **gate system**: each gate must pass before the next one starts. After the 2026-12 documentation review, all gates are reset to **not passed / under re-evaluation**. The earlier claims are kept below as history.

| Gate | Description | Target | Status | Earlier claim (historical) | Why it is not accepted |
|------|-------------|--------|--------|----------------------------|------------------------|
| GATE 1 | Ground truth baselines | Full test set, 3 seeds | ⬜ under re-evaluation | "All results on 10K test images" | records use 2,000 / 9,984 / 768 images; mostly 1 seed |
| GATE 2 | ANN ResNet-18 training | ≥93% CIFAR-10 | ⬜ under re-evaluation | 95.56% ± 0.11% | producing script and checkpoint not in repository |
| GATE 3 | QCFS converter | Gap ≤5% | ⬜ under re-evaluation | 0.95% ± 0.14% at T=32 | hand-written summary; best T chosen on test set; no checkpoint |
| GATE 4 | Methods re-tested | Per-channel, SPIKE-NORM, weight-norm | ⬜ under re-evaluation | "Re-tested on fixed pipeline" | no artifact |
| GATE 5 | NeuroBench reporting | Multi-seed, multi-backend | ⬜ under re-evaluation | "Standard format" | single seed ([results/gate5_seed0_T32.txt](results/gate5_seed0_T32.txt)) |
| NIR | Round-trip verified | Write → Read → Execute | ⬜ under re-evaluation | "0.000000 max abs diff" (ResNet-18) | no committed output |
| GATE 6 | Ship | README, clean examples, reproducible | ⬜ | — | — |

---

## Honesty Rules

These rules are from `CLAUDE.md` and override any instinct to make results sound better:

1. **A failed run is a bug, never a "finding."** If a published method produces bad results, the implementation is broken. Investigate. Do not claim you discovered the method doesn't work.
2. **Full test set only.** CIFAR-10 = 10,000 images. Never report 500-image subsets as results.
3. **≥3 seeds.** Every number is mean ± std. Single runs are not results.
4. **Label hardware precisely.** "Loihi-style simulator" — never "Loihi 3" or "silicon" unless physically run on it.
5. **Gate failure = STOP.** Do not proceed. Do not relabel the target.
6. **Report failures first.** "Gate 2 FAILED. Cause: X. Options: Y."
7. **No marketing language.** No "world-class," "nobody has done this," "🔥." Just measurements.

Earlier versions of this README did not meet these rules. The 2026-12 corrections are recorded in [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md).

### Labeling Convention

| Term | Meaning |
|------|---------|
| **Spiking** | IF/LIF neurons with a stateful membrane; output 0 or spike·threshold. |
| **Quantized** | QCFS graded outputs [0, λ]. Multi-bit. Not spiking. |
| **Conversion** | Starts from a trained ANN. Uses the QCFS → IF pipeline. |
| **Direct training** | SNN trained from scratch via surrogate-gradient BPTT. |
| **Observed / Reproduced / Estimated / Simulated / Physically measured / Unverified** | Evidence classes defined in [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md). |
| **Simulator** | Software model of hardware behaviour (here: NeuroCUDA's own Loihi-style simulator). Not Lava, not physical silicon. |

---

## Comparison to Other Tools

NeuroCUDA is a **systems/tooling project**. It combines existing published methods (QCFS, NIR, NeuroBench) into one pipeline and does not claim novel science per component.

| Tool | What It Does | Notes |
|------|-------------|-------|
| **NIR** | Vendor-neutral graph IR for spiking networks, supported by several simulators and hardware toolchains | A format, not a conversion pipeline |
| **SNNToolBox** | ANN→SNN conversion from Keras/PyTorch, export to PyNN/Brian2/SpiNNaker/Loihi | Established rate-conversion toolbox |
| **snnTorch** | SNN training library (surrogate gradient BPTT) | Focused on direct training |
| **NeuroCUDA** | Conversion (QCFS→IF + BPTT FT) + graph export + backend compilation + NeuroBench-format reporting in one package | Experimental. Hardware paths incomplete; see [Results and Verification Status](#results-and-verification-status). |

**What NeuroCUDA adds beyond the individual components (claims under re-evaluation):**

- **NIRExecutor** (`nir_executor.py`): executes multi-input residual/branch nodes using topological ordering and explicit summation. An earlier claim of a bit-exact (0.000000 max abs diff) ResNet-18 round trip has no committed output and is UNVERIFIED.
- **Integrated pipeline:** QCFS → IF → BPTT FT → measure → export → compile from one package, with the known defects listed under [Known Limitations](#known-limitations).

### Head-to-head: MLP MNIST vs SNNToolBox-style conversion (July 11, 2026)

Same ANN weights (Keras MLP 784→256→256→10, 5 epochs), same T=32, full 10,000 MNIST test images, **1 seed**. Source: [results/compare_snntoolbox_mlp_mnist.json](results/compare_snntoolbox_mlp_mnist.json) (observed record).

| Method | SNN accuracy | Gap vs ANN (97.48%) | Notes |
|--------|--------------|---------------------|--------|
| NeuroCUDA (QCFS→IF + BPTT FT) | 96.87% | 0.61 pp | conversion path used the test set for checkpoint selection |
| SNNToolBox-style rate (percentile IF) | 97.45% | 0.03 pp | Rueckauer-style reimplementation |
| Official `snntoolbox` 0.6.0 | — | — | failed on Keras 3.x (`loss_weights` error), as recorded |

Reproduce: `python scripts/compare_snntoolbox_mlp_mnist.py` → `results/compare_snntoolbox_mlp_mnist.json`.

On this shallow MLP, classic rate conversion retained more accuracy than NeuroCUDA's pipeline in a single run. Whether QCFS helps more on deeper networks has not been established: the ResNet-18 gap figure (0.95%) is UNVERIFIED.

---

## Known Limitations

Defects found in the NC-00 audit (2026-12). Probe IDs P1–P14 refer to that audit. Fixes are scheduled for NC-01C / NC-01D and are **not** part of this documentation correction.

1. **`compile()` ignores `T`, `calibrate` and `percentile`** (P1). Outputs do not change with `T`.
2. **Loihi-style compile mutates the caller's model weights**, and thresholds/biases are not quantised (P2). Conv models give T-invariant output (P3).
3. **`convert()` evaluation on static inputs runs one IF step per batch, and the best checkpoint is chosen on `test_loader`** (P4).
4. **Threshold transfer misalignment** in some layer orderings (P5). **Shared activation modules** become one stateful IF neuron (P6). **Functional activations** (`torch.relu`) are not replaced (P7).
5. **SpiNNaker script generator** uses a constant input, drops biases, thresholds and convolutional layers, and sets negative weights without an inhibitory receptor type (P8). It is not functionally equivalent to the converted model.
6. **BrainScaleS-2 script generator** leaves weight placeholders unsubstituted (P9).
7. **Lava path**: no execution with Lava is demonstrated by the available evidence (Lava was not installed in the audit environment); `_run_lava` is a placeholder. `loihi2_hw` metadata reports hardware while running the in-house simulator (P10).
8. **Dict NIR export**: fails on LIF models, and flattens ResNet-18 to a linear chain (P11).
9. **`neurocuda/qcfs.py` QCFS** has zero gradient (no straight-through estimator) (P12). `models.QCFS` has the fix.
10. **`finetune()`** fails with a backward-twice error (P13).
11. **`energy_estimate()`** is based on parameter counts (P14). The `reproduce.py` energy-saving formula is incorrect (see [Energy](#energy)).
12. **FPGA**: RTL has no synapses; no synthesis report or bitstream was found in the repository; HLS needs an external package.
13. **Packaging**: `snntorch` is required at import but not declared. PyPI 0.2.0 differs from this repository (NC-01B).
14. **Scale**: only small CIFAR-10, N-MNIST, MNIST and CartPole experiments exist, all as historical records.

---

## FAQ

### What's the difference between QCFS outputs and IF spikes?

QCFS outputs are **graded** (quantised values in `[0, λ]`), so a QCFS model is a quantised ANN, not a spiking network. IF neurons have a stateful membrane and output either 0 or `spike × threshold`. QCFS is used as a calibration step to find thresholds; the converted model uses IF neurons.

### Why did the SNN sometimes appear to beat the ANN?

Earlier documentation reported the N-MNIST SNN slightly above its ANN (99.88% vs 99.70%) and called this "consistently reproducible". That difference is a few images out of a 2,000-image subset, and the best checkpoint was selected on the same subset. It is not evidence that the SNN outperforms the ANN, and the claim is withdrawn.

### Why does over-training the ANN hurt CartPole transfer?

This is an **unverified hypothesis** from earlier experiments (no committed artifact). It will be tested before it is stated as a result.

### Can I use this for my own models?

You can try it, as long as you stay within the documented limitations: separate, non-shared `nn.ReLU` modules; adjacent Conv2d→BatchNorm2d pairs for BN folding; and residual blocks exposed via a `shortcut` attribute. Validate any result on a held-out split. Other architectures are not supported reliably yet.

### What hardware can I deploy to?

- **GPU/CPU:** via the PyTorch backends (software; experimental, see known defects).
- **Loihi 2:** no physical Loihi execution is demonstrated by the available evidence. A Loihi-style fixed-point simulator is available; no execution with Lava is demonstrated either.
- **SpiNNaker-1:** a PyNN script generator exists but is not functionally equivalent (P8). A hand-written two-input, two-output-neuron access test is *reported* to have run on SpiNNaker-1 (see [SpiNNaker-1 Access Test](#spinnaker-1-access-test-reported-raw-evidence-not-in-repository)). The available evidence does not show a NeuroCUDA-converted model running on it.
- **BrainScaleS-2:** a PyNN script generator exists, but its output cannot run as written because of unsubstituted placeholders (reproduced in the NC-00 audit, P9). Earlier hardware claims are unverified.
- **FPGA:** HLS/RTL generation is experimental/incomplete; no synthesis report or bitstream was found in the repository.

---

## License & Citation

MIT License — see [LICENSE](LICENSE) for details.

```bibtex
@software{neurocuda2026,
  title    = {NeuroCUDA: A PyTorch-to-Neuromorphic Compiler with
              NIR Export and NeuroBench Reporting},
  author   = {Krishna Varma},
  year     = {2026},
  url      = {https://github.com/Krishnav1/neurocuda}
}
```

---

<div align="center">

**An experimental PyTorch → SNN conversion toolkit. Evidence status for every claim: [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md).**

</div>
