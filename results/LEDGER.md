# Results Ledger — provenance of historical records

*Created in the documentation audit of 2026-12-13, against commit `6f575b3cb1a865dda6b0ae953e4e051f59d1fbda`.*

This ledger describes the historical result artifacts in this repository and the claims that have no artifact. **The artifacts themselves are preserved unchanged.** Do not edit, move, rename, re-encode or delete them. Supersede them with new, separately versioned records instead.

## How to read this ledger

**Fields.** Each entry gives:
- the artifact's SHA-256 at the audit baseline;
- the commit that first added it, as visible in the audit clone (see the note on history below);
- the script that produced it;
- the number of test images, seeds and selection method;
- the evidence class and claim status (defined in [docs/EVIDENCE_STATUS.md](../docs/EVIDENCE_STATUS.md));
- known issues;
- where the record was cited publicly.

**Note on history.** The audit clone was shallow: its oldest visible commit is `41e83b1` (2026-06-21). "First added" therefore means "present at or before" that commit.

**Verifying the files.** From the repository root:

```bash
sha256sum -c <<'EOF'
07dc8bd624af7c442cb127af9ff834353f0cfa13eaff07157c0d291ff4d92ea6  results/gate3_results.md
caae737c4a615ae15ecf79db38f7e9510ee2f7b9bc2f0c2e5a4306565cccfdd5  results/ground_truth.md
a8e2b946c485f4189b3907aa1cc763184fc8f60e31a652a700b07a4ec623287c  results/compare_snntoolbox_mlp_mnist.json
e07450072cc80eacb6c7ff4b3353b4e6e5fe4031843069bc25d6f521cd61bd0d  results/fpga_validation.json
540637ff696ee3e56986f76ec727e97b6f0f2924407e71f6dfbc67ff9a2b5d8d  results/lava_gate_l2.json
5c81c001516485333590a4032c9920884d8d7cadc95d97ef99cc66ddb2613b13  results/gate5_seed0_T32.txt
c0e5061dbdad54857b7ba931822de5dd99f3d2ec10a54ffa1fece0e7f8faa839  results/fpga_rtl/neurocuda_snn.sv
5c2b927745e2eb3b60d5c6c96e15ff7b05010dfceec673a16275ec68e9de91b0  results/fpga_rtl/neurocuda_snn.xdc
8550273286ca7bebe536745e2ef6d8829d9b0f6e668c960253c155333d1db39d  results/fpga_rtl/tb_neurocuda_snn.sv
bc0b58d684e44bd63aa1ef3f1ed2ae1e36ab17df7b3c56dc7b13bf70f3ef3bc6  examples/final_results.json
51321c10e28f83c7c9c4b90e1af9a1b665d9369b3f1e6aece3854639cfe70b87  examples/resnet_results.json
e2f8fc3fc968d15f6c888c4e9abd64398f2f9d33227ec8b4e4f2c9c1a08fc01f  examples/sew_results.json
d9f19d4b5bce2d4a2770afbd2cfeb5ac4b0e1b5e7ff838090b02a695275df7d5  rEPORT 1/job420186_result.txt
56b8e30bcbb987e58383a2128b0923cc2dc62855adc050987ddb0c07b3933108  mlp_mnist_weights.npz
2bfad465e8e188b4466ea57c6026992a8e9f1e760f8adc72fe3701a183a9e083  docs/INRC_Proposal_NeuroCUDA_Quantaracore.md
690ceaab2be4ed9680cc0f8336e25dd5e52405d8e7a4cf343705fe978323c384  docs/INRC_Proposal_NeuroCUDA_Quantaracore.pdf
EOF
```

---

## A. Artifact entries

### L01 — `results/gate3_results.md` (GATE 3 summary)

| Field | Value |
|---|---|
| SHA-256 | `07dc8bd624af7c442cb127af9ff834353f0cfa13eaff07157c0d291ff4d92ea6` |
| First added | `41e83b1` (2026-06-21) or earlier |
| Content | Header: ANN ResNet-18 95.56% ± 0.11%. Table of per-seed conversion gaps at T=4/8/16/32. Mean T=32 gap 0.95% ± 0.14% (3 seeds). |
| Producing script | `gate3_qcfs_convert.py` (present). The ANN came from `gate2_train_ann.py` (**not in repository**). |
| Test images | stated "full 10K CIFAR-10" |
| Seeds | 3 (stated) |
| Selection | the script reports the best SNN accuracy over the evaluated T values, each evaluated on the test set |
| Evidence class | Observed (a hand-written summary document; no raw logs; no checkpoints committed) |
| Claim status | UNVERIFIED |
| Derived public claim | "ResNet-18 SNN 94.61% ± 0.14%" = 95.56 − 0.95. This is a **derived** figure, and ± 0.14 is the std of the gap, not of an accuracy. Retained only as a historical derived figure. |
| Cited in | README (earlier versions), Krishnav1_README.md, HF card `resnet18-cifar10-snn`, CLAUDE.md |

### L02 — `results/ground_truth.md` (GATE 1 summary)

| Field | Value |
|---|---|
| SHA-256 | `caae737c4a615ae15ecf79db38f7e9510ee2f7b9bc2f0c2e5a4306565cccfdd5` |
| First added | `41e83b1` (2026-06-21) or earlier |
| Content | StrongCNN / CIFAR-10: ANN 80.4%, SNN converted 62.2%, SNN fine-tuned 74.3%, gap 6.1%, T=64, 3.7M params. Notes a lost StrideCNN model. |
| Producing script | not identified with certainty |
| Test images | stated "full 10,000". The matching JSON (L10) implies 9,984 (drop_last). |
| Seeds | 1 |
| Selection | fine-tuned result evaluated on the test set |
| Evidence class | Observed |
| Claim status | UNVERIFIED |
| Cited in | CLAUDE.md, HF card `strongcnn-cifar10-snn` (which shows gap 6.0, 4.8M params and T=16, conflicting with this record) |

### L03 — `results/compare_snntoolbox_mlp_mnist.json`

| Field | Value |
|---|---|
| SHA-256 | `a8e2b946c485f4189b3907aa1cc763184fc8f60e31a652a700b07a4ec623287c` |
| First added | `cf459a1` (2026-07-11) |
| Content | MLP 784→256→256→10 / MNIST, T=32, seed 0. ANN 97.48%. NeuroCUDA SNN 96.87%. SNNToolBox-style rate conversion 97.45%. Official snntoolbox 0.6.0 recorded an error. |
| Producing script | `scripts/compare_snntoolbox_mlp_mnist.py` (present) |
| Test images | 10,000 |
| Seeds | 1 |
| Selection | NeuroCUDA `convert()` uses the test set for checkpoint selection |
| Evidence class | Observed |
| Claim status | SUPPORTED as a single-seed record. NeuroCUDA arm optimistically biased. |
| Known issues | Contains a local Windows working-directory path (non-sensitive) |
| Cited in | README |

### L04 — `results/fpga_validation.json`

| Field | Value |
|---|---|
| SHA-256 | `e07450072cc80eacb6c7ff4b3353b4e6e5fe4031843069bc25d6f521cd61bd0d` |
| First added | `41e83b1` (2026-06-21) or earlier |
| Content | NIR → HLS export metadata for a demo model; Python C-model simulation summary; LUT/FF *estimates*. The `hdl` step recorded an error (`'NIRGraph' object has no attribute 'populations'`). |
| Evidence class | Observed (generation metadata); resource figures are Estimated |
| Claim status | No synthesis report, bitstream or FPGA run log was found in the repository. "FPGA pipeline working" claims are MISLEADING. |
| Cited in | INRC proposal (I05) |

### L05 — `results/lava_gate_l2.json`

| Field | Value |
|---|---|
| SHA-256 | `540637ff696ee3e56986f76ec727e97b6f0f2924407e71f6dfbc67ff9a2b5d8d` |
| First added | `6cfa815` (2026-07-11) |
| Content | MLP / MNIST, T=32. GPU 96.72%, CPU 96.72%, `loihi` 96.69%, `loihi2_lava` 96.69% with `execution_mode: neurocuda_loihi_sim`. GATE L2 "passed". |
| Producing script | `reproduce.py --lava-gate` / `nc.verify()` |
| Test images | 10,000 |
| Seeds | 1 |
| Evidence class | Simulated (software backends only; the record shows fallback mode, not execution with Lava) |
| Claim status | SUPPORTED as a software-simulation record. MISLEADING if described as Lava or Loihi validation. |
| Cited in | README, docs/LAVA_SETUP.md |

### L06 — `results/gate5_seed0_T32.txt` (GATE 5 NeuroBench record)

| Field | Value |
|---|---|
| SHA-256 | `5c81c001516485333590a4032c9920884d8d7cadc95d97ef99cc66ddb2613b13` |
| First added | `41e83b1` (2026-06-21) or earlier; the file is dated 2026-06-20 |
| Content | ResNet-18 SNN, CIFAR-10, T=32. ClassificationAccuracy 87.34%, ActivationSparsity 93.67%, operation counts, modeled footprint. |
| Producing script | `gate5_neurobench.py` (present) |
| Test images | 10,000 (as recorded) |
| Seeds | 1 (seed 0) |
| Evidence class | Observed |
| Claim status | Observed single run. Checkpoint provenance uncertain (no checkpoint committed). **Not a benchmark**, and not a replacement for any headline figure. |
| Known issues | Recorded 87.34% is far below the derived 94.61% for the same architecture and T. The discrepancy is unexplained (possibly a different checkpoint or pipeline). The "93.7% sparsity" figure published elsewhere comes from this run. |
| Cited in | README (sparsity only, earlier versions) |

### L07–L09 — `results/fpga_rtl/` (`neurocuda_snn.sv`, `neurocuda_snn.xdc`, `tb_neurocuda_snn.sv`)

| Field | Value |
|---|---|
| SHA-256 | `.sv` `c0e5061dbdad54857b7ba931822de5dd99f3d2ec10a54ffa1fece0e7f8faa839`; `.xdc` `5c2b927745e2eb3b60d5c6c96e15ff7b05010dfceec673a16275ec68e9de91b0`; `tb_*.sv` `8550273286ca7bebe536745e2ef6d8829d9b0f6e668c960253c155333d1db39d` |
| First added | `41e83b1` (2026-06-21) or earlier |
| Content | Generated SystemVerilog, constraints and testbench |
| Evidence class | Observed (generated code) |
| Claim status | Incomplete: the RTL contains no synaptic weights or connectivity. No simulation log or synthesis report is committed. |

### L10 — `examples/final_results.json` (StrongCNN)

| Field | Value |
|---|---|
| SHA-256 | `bc0b58d684e44bd63aa1ef3f1ed2ae1e36ab17df7b3c56dc7b13bf70f3ef3bc6` |
| First added | `41e83b1` (2026-06-21) or earlier; file date 2026-06-19 |
| Content | StrongCNN: `ann_full_10k` 80.39, `snn_converted` 62.17, `snn_finetuned` 74.34, gap 6.05, T=64, per-class accuracies |
| Test images | 9,984 (the values are exact multiples of 1/9,984, despite the key name `ann_full_10k`) |
| Seeds | 1 |
| Evidence class | Observed |
| Claim status | UNVERIFIED (test-set evaluation of the fine-tuned model; single seed) |

### L11 — `examples/resnet_results.json`

| Field | Value |
|---|---|
| SHA-256 | `51321c10e28f83c7c9c4b90e1af9a1b665d9369b3f1e6aece3854639cfe70b87` |
| First added | `41e83b1` (2026-06-21) or earlier; file date 2026-06-19 |
| Content | ResNet (resnet_pipeline): ANN 92.06, SNN pre-FT 18.36, SNN post-FT 70.05, gap 22.0, T=64 |
| Producing script | `examples/resnet_pipeline.py` (uses a 1,000-image test subset with drop_last) |
| Test images | 768 |
| Seeds | 1 |
| Evidence class | Observed |
| Claim status | UNVERIFIED (subset) |
| Cited in | CLAUDE.md |

### L12 — `examples/sew_results.json`

| Field | Value |
|---|---|
| SHA-256 | `e2f8fc3fc968d15f6c888c4e9abd64398f2f9d33227ec8b4e4f2c9c1a08fc01f` |
| First added | `41e83b1` (2026-06-21) or earlier; file date 2026-06-19 |
| Content | SEW-ResNet direct SNN: `best_val` 67.66, `T_train` 4, 50 epochs |
| Producing script | `examples/train_sew_resnet.py`. `best_val` is the best epoch evaluated on the test loader. |
| Test images | 9,984 |
| Seeds | 1 |
| Evidence class | Observed |
| Claim status | UNVERIFIED (test-set epoch selection; the T used for evaluation is recorded inconsistently: "T=8" in docs, `T_train` 4 here) |
| Cited in | CLAUDE.md, HF card |

### L13 — `rEPORT 1/job420186_result.txt` (SpiNNaker access test summary)

| Field | Value |
|---|---|
| SHA-256 | `d9f19d4b5bce2d4a2770afbd2cfeb5ac4b0e1b5e7ff838090b02a695275df7d5` |
| First added | `a3ba33a` (2026-07-17) |
| Content | A typed summary reporting EBRAINS SpiNNaker-1 job #420186 (2026-07-17). The network was a hand-written PyNN test with **two spike-source inputs and two output neurons** (IF_curr_exp), one-to-one, weight 5.0, run for 10 ms. Reported output: each output neuron emitted 2 spikes. The summary also reports job #420148 (2026-07-13) with the same result. |
| Producing script | `run.py` according to the summary (**not in repository**) |
| Evidence class | Observed (a typed summary of a reported hardware run). Raw job logs were **unavailable to the 2026-12 review**. |
| Claim status | "A hand-written two-input, two-output-neuron test is reported to have run on SpiNNaker-1": **reported, raw evidence unverified**. "SpiNNaker deployment verified / physical silicon confirmed" for NeuroCUDA: **MISLEADING**. The test network was not produced by the NeuroCUDA compiler, and **end-to-end execution of a NeuroCUDA-converted model on SpiNNaker-1 has not been demonstrated by the available evidence.** |
| Job #420148 | No artifact in this repository. Earlier CLAUDE.md text said its results archive was stored on the owner's EBRAINS drive; that archive was not available to the review. |
| Handling | Preserve unchanged. If original job records become available, keep them private and add only their SHA-256 and a non-sensitive excerpt here. **Never reconstruct missing logs.** |

### L14 — `mlp_mnist_weights.npz`

| Field | Value |
|---|---|
| SHA-256 | `56b8e30bcbb987e58383a2128b0923cc2dc62855adc050987ddb0c07b3933108` |
| First added | `6cfa815` (2026-07-11) |
| Content | MLP weights and biases: fc1 (256×784), fc2 (256×256), fc3 (10×256) |
| Used by | `reproduce.py`, `ebrains_brainstyles2_mlp_mnist.py` |
| Evidence class | Observed (model artifact; no accuracy recorded with it) |
| Claim status | n/a. The provenance (training script, seed) is not recorded. |

### L15–L16 — `docs/INRC_Proposal_NeuroCUDA_Quantaracore.md` / `.pdf`

| Field | Value |
|---|---|
| SHA-256 | `.md` `2bfad465e8e188b4466ea57c6026992a8e9f1e760f8adc72fe3701a183a9e083`; `.pdf` `690ceaab2be4ed9680cc0f8336e25dd5e52405d8e7a4cf343705fe978323c384` |
| First added | `6cfa815` (2026-07-11) |
| Content | INRC interest proposal. The document states it was submitted on 2026-06-28. |
| Submission status | **Unknown.** The document's own statement is the only evidence, and the repository holds no independent record of sending. |
| Claim status | Historical document, preserved unchanged. It contains claims later found unsupported (see [docs/EVIDENCE_STATUS.md](../docs/EVIDENCE_STATUS.md), items I01–I15). |

---

## B. Claims with no artifact

| ID | Claim (as published) | Where | Status |
|---|---|---|---|
| N01 | "CPU bit-exact: 0 / 256K spike deviation vs GPU" | README, CLAUDE.md, INRC, PyPI 0.2.0 | UNVERIFIED. No source; it was previously retracted in commit `ed6a4c2`, then re-added. **Withdrawn.** |
| N02 | "Loihi 2: 0 / 100K+ spike diffs vs published Loihi equations" | README, INRC | MISLEADING. The test compares the implementation with a NumPy re-implementation of the same equations (`tests/test_lava_equivalence.py`). |
| N03 | "BrainScaleS-2: 138-neuron SNN with trained weights deployed to chip 57, spike trains verified 2026-06-28" | README, INRC | UNVERIFIED. No log or output committed. |
| N04 | "NIR round trip 0.000000 max abs diff on full ResNet-18" | README | UNVERIFIED. No committed output. |
| N05 | N-MNIST "99.88% ± 0.02%" (ANN 99.70%) | README, PyPI, HF, INRC | UNVERIFIED and optimistically biased: 2,000-image subset, shared ANN checkpoint, test-set selection. No committed output. |
| N06 | Robotics "99.95%", "13.02 µJ", "49% energy reduction" | README, HF | 99.95: UNVERIFIED (single run, 2,000-image subset). 13.02 µJ: Estimated. 49%: **INCORRECT** (formula). |
| N07 | MLP / MNIST "97.4%" (ANN 97.8%) | README, CLAUDE.md, HF, INRC | CONFLICTING with L03 and L05. No artifact. |
| N08 | CartPole "19% ± 26%" (5 or 7 seeds), "100% solved" | README, HF | UNVERIFIED. The lif-dqn figures (100.0, 68.5) are hard-coded constants in `scripts/export_hub_models.py`. |
| N09 | "Multi-backend deployment: GPU/CPU/Loihi ≤1.2% deviation" | CLAUDE.md, HONEST_ASSESSMENT | UNVERIFIED. The only artifact (L05) shows 0.03 pp between software backends. |
| N10 | "Post-conversion fine-tuning: +7–52% gain" | CLAUDE.md | MISLEADING. Derived from L10/L11 (test-set / subset records). |
| N11 | Docker image "26GB" (README badge) | README | UNVERIFIED. No published image or measurement. Badge replaced with a neutral label. |
| N12 | "Energy measured … with Loihi 2 energy constants" (15.74 / 0.93 / 16.67 mJ) | README | INCORRECT. Analytical estimate, not a measurement. **Withdrawn.** |
