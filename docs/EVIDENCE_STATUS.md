# Evidence Status

*Documentation audit of 2026-12-13, against commit `6f575b3cb1a865dda6b0ae953e4e051f59d1fbda`.*

This document records:
- what NeuroCUDA has and has not demonstrated;
- the status of every public claim reviewed in the audit;
- which claims were withdrawn;
- which defects remain open.

Provenance and hashes for each historical artifact are in [results/LEDGER.md](../results/LEDGER.md).

**Summary**
1. No result in this repository is a validated benchmark.
2. The available evidence shows NeuroCUDA running converted models in software only: the GPU and CPU backends, plus an in-house Loihi-style fixed-point simulator.
3. End-to-end execution of a NeuroCUDA-converted model on any neuromorphic chip has not been demonstrated by the available evidence.
4. No verifiable physical energy measurements were found in the reviewed repository. Every energy figure in it is an analytical estimate.
5. Evaluation quality varies across historical records. Some report the full test set and others used subsets; most are single-seed; several used test-set selection; some lack provenance.

---

## 1. Vocabulary

### 1.1 Evidence class — how a statement is known

| Class | Definition | Example in this repository |
|---|---|---|
| **Observed** | Read directly from a committed artifact or from the code, without re-running. | `results/gate5_seed0_T32.txt` records 87.34%. |
| **Reproduced** | Re-run independently under recorded conditions, giving the same outcome. | NC-00 audit probes P1–P14; portable test result 76 passed / 2 skipped. |
| **Estimated** | Computed analytically from a model or published constants; not measured. | All energy figures; FPGA LUT/FF figures. |
| **Simulated** | Produced by software emulating hardware behaviour. | `loihi` backend outputs; `results/lava_gate_l2.json` (fallback mode). |
| **Physically measured** | Produced on physical hardware, with raw logs retained and hashed. | None for NeuroCUDA-converted models. |
| **Unverified** | Asserted with no checkable evidence. | "0/256K"; BrainScaleS-2 "chip 57"; Docker "26GB". |

A **historical report** is an observed record of an earlier claim or result. Its presence in the repository does not make the claim validated.

### 1.2 Claim status — whether a public statement is right

| Status | Definition | Treatment |
|---|---|---|
| **SUPPORTED** | Evidence matches the claim and its stated scope. | Keep, with scope stated. |
| **UNVERIFIED** | No checkable evidence either way. It may be true. | Keep only as a labelled historical record. |
| **MISLEADING** | Evidence exists, but the wording overstates it (for example a simulator described as hardware, or an estimate described as a measurement). | Qualify. |
| **CONFLICTING** | Different records give different values. | Show all records; re-measure. |
| **INCORRECT** | Contradicted by committed evidence, by the code, or by arithmetic. | Withdraw (Section 4). |

### 1.3 Rules for future text

- Every performance number states its evidence class, number of test images, number of seeds, selection method and source artifact.
- The words "verified", "validated", "confirmed", "measured" and "hardware" may only be used with evidence class Reproduced or Physically measured, and must name the artifact.
- A failed or poor result is a defect to investigate. It is never presented as a property of a published method (CLAUDE.md, Prime Directive 1).

---

## 2. Backend and feature status

**Main labels:**
- **implemented**: the code path exists and runs.
- **experimental**: runs, but has known correctness defects.
- **incomplete**: does not produce a functionally equivalent or executable result.
- **unsupported**: no code exists.

**Additional flags:**
- **locally tested**: passes tests or probes in the audit environment (CPU, Linux, Python 3.12).
- **simulator only**: software only; no hardware involved.
- **hardware verified**: a converted model executed on the named hardware, with raw evidence retained.

| Backend / feature | Main label | Locally tested | Simulator only | Hardware verified | Open defects |
|---|---|---|---|---|---|
| `gpu` | experimental | yes (CUDA unavailable in audit; CPU fallback) | n/a | n/a | P1 |
| `cpu` | experimental | yes | n/a | n/a | P1 |
| `loihi` (in-house fixed-point simulator) | experimental | yes | **yes** | no | P2, P3 |
| `loihi2_lava` | incomplete | fallback mode only | yes | no | P10 |
| `loihi2_hw` | incomplete | no | — | **no** | P10 |
| `spinnaker` | incomplete (script generation) | script generation only | — | **no** | P8 |
| SpiNNaker access test (hand-written, not compiler output) | — | — | — | reported; raw evidence unavailable to the review | see Section 3 |
| `brainscales2` | incomplete (script generation) | script generation only | — | **no** | P9 |
| FPGA RTL (`results/fpga_rtl/`, `verilog_export.py`) | incomplete | no | — | no | no synapses; HDL step errored |
| FPGA HLS (`to_hls_cpp`) | experimental | no (needs external `sc_neurocore`) | — | no | — |
| Official NIR export (`backends/nir_bridge.py`, MLP) | implemented | yes | n/a | n/a | — |
| Dict graph export (`nc.to_nir`, `ir.py`) | experimental | partial | n/a | n/a | P11 |
| `convert()` | experimental | yes | n/a | n/a | P4–P7 |
| `compile()` | experimental | yes | n/a | n/a | P1, P2 |
| `finetune()` | incomplete | yes (fails) | n/a | n/a | P13 |
| `verify()` | implemented (software backends only) | yes | yes | n/a | — |
| `energy_estimate()` | experimental (estimate) | yes | estimate | n/a | P14 |
| `hub` | experimental | partial | n/a | n/a | resnet18 / strongcnn / sew raise `NotImplementedError`; HuggingFace contents not verified |
| `neurocuda/qcfs.py` standalone QCFS | experimental | yes | — | — | P12 |
| Akida | **unsupported** | — | — | — | no code |
| Loihi 3 | **unsupported** | — | — | — | no code |
| ROS2 / Gazebo / Foxglove | frozen; not assessed | no | — | — | — |

---

## 3. SpiNNaker-1 record

A typed summary, `rEPORT 1/job420186_result.txt` (SHA-256 `d9f19d4b…75df7d5`), reports the following:
- A **hand-written** PyNN test network with **two spike-source inputs and two output neurons** (IF_curr_exp, one-to-one, weight 5.0) ran on SpiNNaker-1 at the University of Manchester.
- The jobs were #420186 (2026-07-17) and #420148 (2026-07-13).
- Each output neuron emitted 2 spikes.

Limits of this evidence:
- The original job logs and the script (`run.py`) were **not available to the 2026-12 review**.
- The test network was not produced by the NeuroCUDA compiler.
- **End-to-end execution of a NeuroCUDA-converted model on SpiNNaker-1 has not been demonstrated by the available evidence.**

The `spinnaker` backend's generated script is not functionally equivalent to the converted model (P8). That work is planned in NC-02A and NC-02B.

---

## 4. Withdrawn claims

These statements appeared in earlier public text. They are withdrawn because they are **incorrect** (contradicted by evidence, code or arithmetic), or because they are unsourced claims that should not remain in current text. The original wording is kept here and in git history.

| # | Original wording (abridged) | Where it appeared | Reason |
|---|---|---|---|
| W01 | "Physical silicon confirmed. SpiNNaker-1 deployment verified" | README, CLAUDE.md | Only a hand-written access test is reported; not compiler output (MISLEADING). Replaced with the accurate description in Section 3. |
| W02 | "All numbers are on full test sets with ≥3 seeds"; "Verified honest numbers: full test sets, 3 seeds … no cherry-picking" | README, PyPI 0.2.0 description, HF cards (boilerplate), planning docs | INCORRECT: several records use 2,000 / 9,984 / 768 test images, most use 1 seed, and several used test-set selection |
| W03 | "49% energy reduction vs ANN" | README, PyPI 0.2.0, HF robotics card, demo text | INCORRECT formula: the SNN cost included a dense term, and the saving was computed against ANN + SNN |
| W04 | Energy table "Measured … with Loihi 2 energy constants" (15.74 / 0.93 / 16.67 mJ, 13.02 µJ) | README | INCORRECT: these are analytical estimates, not measurements |
| W05 | "CPU bit-exact, 0 / 256K spike deviation" | README, CLAUDE.md, INRC, PyPI 0.2.0 | No source; previously retracted in `ed6a4c2` |
| W06 | "conversion is lossless"; "SNN matches or beats the ANN"; "consistently reproducible" | README | INCORRECT / unsupported: the margin is a few images on a test-selected 2,000-image subset |
| W07 | "This is a data requirement, not a code bug. The converter is verified correct." | README | INCORRECT: the NC-00 audit reproduced converter defects P1–P13 |
| W08 | "QCFS is continuous and differentiable" | README | INCORRECT: QCFS is piecewise constant and needs a straight-through estimator |
| W09 | "Skip connections supported"; "any PyTorch model … should work" | README | INCORRECT: residual detection relies on a `shortcut` attribute; shared/functional activations mishandled |
| W10 | `stats['conversion_time']`; `finetune(..., lr=1e-4, device=None)` | README API docs | INCORRECT API documentation |
| W11 | "70 tests … synthetic data only … <3 s" | README, profile README | INCORRECT: 76 passed / 2 skipped on the portable subset; 2 files need a local dataset |
| W12 | Hub `resnet18-cifar10-snn` ✅ / "production" | README, HF card | INCORRECT: `hub.load()` raises `NotImplementedError` |
| W13 | `lif-dqn-cartpole-snn` "100% solved — always", 68.5% sparsity | README, HF card | Not measured: the export script returns the constants 100.0 and 68.5 without evaluating |
| W14 | "Akida" listed as a deployment backend | GitHub repository description | INCORRECT: no Akida backend exists in the repository |
| W15 | "Industry's first pip-installable neuromorphic compiler" | profile README, planning docs | Unsupported superlative (marketing language) |
| W16 | `gate2_train_ann.py`, `gate4_fix_layer_norm.py`, `checkpoints/` described as repository contents | README | INCORRECT: not in the repository |
| W17 | All gates ✅ (GATE 1–5, NIR) | README | Not supported by committed evidence. Gates reset to "under re-evaluation". |
| W18 | Earlier "What doesn't work" figures ("20.2%", "49% on NMNIST") presented as method properties | README | No artifact. They were also framed as findings, contrary to Prime Directive 1. |
| W19 | Docker image "26GB" badge | README | UNVERIFIED. Replaced by a neutral "Dockerfile provided" badge. |

---

## 5. Historical figures retained with labels

| Figure | Retained as | Note |
|---|---|---|
| ResNet-18 SNN 94.61% ± 0.14% | **historical derived figure** (UNVERIFIED) | 95.56 − 0.95; ± is the gap std. Not replaced by any other number. |
| ResNet-18 SNN 87.34% | observed single run (not a benchmark) | `results/gate5_seed0_T32.txt`. Not promoted to a headline. |
| ResNet-18 ANN 95.56% ± 0.11%; gap 0.95% ± 0.14% | historical records (UNVERIFIED) | Producing script and checkpoints not in repository |
| N-MNIST SNN 99.88% ± 0.02% | historical record (UNVERIFIED, optimistically biased) | 2,000-image subset |
| MLP / MNIST 97.4% / 96.87% / 96.72% / 96.69% | conflicting records | Re-measurement in NC-01E |
| StrongCNN 74.3%, SEW-ResNet 67.7%, ResNet pipeline 70.1% | historical records (UNVERIFIED) | Subsets or test-selected |
| SNNToolBox comparison 96.87% vs 97.45% | observed single-seed record | NeuroCUDA arm test-selected |

---

## 6. Open defects (NC-00 audit probes)

**Fixes are not part of the documentation correction (NC-01A).**

| ID | Defect | Target milestone |
|---|---|---|
| P1 | `compile()` ignores `T`, `calibrate`, `percentile` | NC-01D |
| P2 | Loihi compile mutates caller weights; thresholds/biases not quantised | NC-01D |
| P3 | Loihi conv output T-invariant | NC-01D |
| P4 | `convert()` IF evaluation: 1 step per batch on static data; best checkpoint chosen on `test_loader` | NC-01C / NC-01D |
| P5 | Threshold transfer misaligned | NC-01D |
| P6 | Shared ReLU module becomes one stateful IF | NC-01D |
| P7 | Functional activations (`torch.relu`) not replaced | NC-01D |
| P8 | SpiNNaker script: constant input, no biases/thresholds, conv dropped, negative weights without inhibitory receptor | NC-02A |
| P9 | BrainScaleS-2 script: unsubstituted weight placeholders | NC-01D (deferred; not on the first hardware path) |
| P10 | No execution with Lava demonstrated (Lava absent in the audit environment); `_run_lava` placeholder; `loihi2_hw` metadata says hardware while simulating | NC-01D |
| P11 | Dict NIR export: LIF error; ResNet-18 flattened to a linear chain | NC-01D |
| P12 | `neurocuda/qcfs.py` QCFS has zero gradient (no STE) | NC-01D |
| P13 | `finetune()` backward-twice error | NC-01D |
| P14 | `energy_estimate()` parameter-count based; `reproduce.py` energy formula incorrect | NC-01C |

### 6.1 Claims in code and package metadata (deferred, not edited in NC-01A)

These strings make public claims but live in code or package metadata, so they are deferred:

| Location | Claim | Target |
|---|---|---|
| `neurocuda/hub.py` `MODEL_REGISTRY` | Historical accuracy/sparsity/energy figures, "production" status labels, "pre-validated", "92% sparse", parameter counts 17,922 (correct: 17,410), StrongCNN 4.8M / T=16 / gap 6.0 | NC-01B |
| `scripts/upload_to_huggingface.py` | Card boilerplate "measured on the full test set with ≥3 seeds"; repository URL; licence block without dataset terms | NC-01B |
| `scripts/export_hub_models.py` | Hard-coded `return 100.0, 68.5`; hard-coded ANN 99.70; 2,000-image test subsets; mislabelled "direct LIF training" | NC-01B / NC-01C |
| `pyproject.toml` / `setup.py` | Project URLs `github.com/neurocuda/neurocuda`; `snntorch` not a core dependency; summary "deployment (GPU, CPU, Loihi 2, FPGA)" | NC-01B |
| `neurocuda/backends/spinnaker.py`, `brainscales.py` | `is_simulator = False`, `hardware_type = "physical_silicon"`, descriptions claiming silicon | NC-01D |
| `neurocuda/backends/loihi.py` | Description "bit-accurate simulator … validated" | NC-01D |
| `neurocuda/backends/loihi2_lava.py` | Hardware metadata while running the in-house simulator | NC-01D |
| `reproduce.py` | Docstring "reproduces every verified number in the README"; README cross-check targets; energy formula | NC-01C |
| `examples/*.py` printouts | "8-bit footprint modeled for Loihi 2 / Akida" and similar | NC-01B |

---

## 7. Historical documents and external publications

**INRC proposal** (`docs/INRC_Proposal_NeuroCUDA_Quantaracore.md` / `.pdf`)
- Preserved unchanged as a historical record. Whether it was submitted is unknown: the only evidence is the document's own statement.
- It contains claims later found unsupported:
  - Loihi "validated" (MISLEADING);
  - "0/256K" (no source);
  - SpiNNaker MLP "compiles" (the generated script is not equivalent);
  - BrainScaleS-2 "chip 57" (UNVERIFIED);
  - "3 chips / physical silicon" (INCORRECT);
  - accuracy figures from subsets or single seeds;
  - a QCFS citation that differs from the repository's own (Bu et al., ICLR 2022);
  - "per-channel" quantisation (Linear layers are per-tensor);
  - "MIT … public domain" (imprecise).

**Planning documents** (`STRATEGY.md`, `docs/GROWTH_STRATEGY.md`, `docs/HONEST_ASSESSMENT.md`, `docs/NEUROMORPHIC_BOOST.md`, `docs/PLATFORM_PLAN.md`, `docs/ROS2_*.md`, `docs/SYNFIRE_INTEGRATION.md`)
- Preserved, with a warning banner at the top of each. Their draft posts must not be published.

**External publications**
- These carry claims withdrawn above: the PyPI 0.2.0 description, the GitHub repository description, HuggingFace model cards (contents not independently verified), and the owner's profile page.
- PyPI releases cannot be edited. A corrected description is planned for the next release.
- Corrections to external services are owner actions and are not made from this repository.

**Model cards** (`scripts/hub_models/`)
- Historical; see [scripts/hub_models/NOTICE.md](../scripts/hub_models/NOTICE.md).
