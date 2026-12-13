# C7 protocol — MNIST 784-100-10 bias-free MLP, ANN to SNN conversion

Status: **for owner approval. The final test set has not been evaluated.**
Script: `scripts/experiments/mnist_mlp_convert.py`. Its `PROTOCOL` dictionary holds the
same values as this document. Owner decisions (kept unchanged after the validation dry
run): the targets below, seeds 0–2, the 55k/5k/10k split, the deterministic rate code,
the 20-epoch ANN recipe and the validation-only timestep rule of section 5.

The run has two phases (section 7): `develop` (training and validation only; it writes
frozen checkpoints) and `evaluate-test` (the single official test evaluation of those
frozen checkpoints). `evaluate-test` requires the SHA-256 of this file **and** the
approved implementation commit, so a test run is tied to the exact reviewed text and code.

## 1. Question

Can a fresh bias-free 784-100-10 MLP, trained on MNIST and converted by NeuroCUDA to an
integrate-and-fire SNN with deterministic rate-coded input, reach these targets?

| Target | Value |
|---|---|
| ANN mean test accuracy | ≥ 97.0 % |
| Mean gap, ANN − SNN | ≤ 1.0 percentage point |
| Selected timesteps | T* ≤ 64 |

All means are over three independently trained seeds, on the untouched 10,000-image test set.

## 2. Data

- **Source:** the canonical compressed MNIST IDX files only. Uncompressed copies are not
  accepted. Before a file is parsed, its size, MD5 and SHA-256 must equal the pinned values
  (MD5: the published values, also used by torchvision; size and SHA-256: TensorFlow
  Datasets `url_checksums/mnist.txt`):

  | File | Bytes | SHA-256 |
  |---|---|---|
  | `train-images-idx3-ubyte.gz` | 9,912,422 | `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609` |
  | `train-labels-idx1-ubyte.gz` | 28,881 | `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c` |
  | `t10k-images-idx3-ubyte.gz` | 1,648,877 | `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6` |
  | `t10k-labels-idx1-ubyte.gz` | 4,542 | `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6` |

  The same values (and the MD5s) are in `MNIST_FILES` in the script. The two training values match the files
  used in development. The two test values were taken from the public list; the test files
  have not been opened.
- **IDX validation:** magic number (unsigned byte; 3 dims for images, 1 for labels), exact
  dimensions (60,000 × 28 × 28 / 60,000 for train; 10,000 × 28 × 28 / 10,000 for test),
  exact payload length, equal image and label counts, labels in 0–9.
- **Train / validation:** the 60,000 training images are split once into 55,000 training
  and 5,000 validation images.
  - The split is a `torch.randperm` permutation with `split_seed = 0`. The same split is
    used for every seed.
  - Disjointness is asserted, and the SHA-256 of both index lists is recorded.
- **Test:** the 10,000 `t10k` images.
  - The loader refuses the test split (`TestSetLocked`) unless the official preflight of
    section 7 has passed. `develop` reads only the two training files.
  - Test data is used for nothing else: no calibration, no checkpoint, hyperparameter or
    timestep selection, no threshold setting.
- **Input:** pixel / 255, in [0, 1], flattened to 784 values. No normalisation, so the rate
  code needs no clipping.

## 3. Model and training (per seed s ∈ {0, 1, 2})

`set_seed(s)` seeds Python, NumPy and PyTorch. The data order uses
`torch.Generator().manual_seed(s)` for ANN training and `1000 + s` for conversion.

1. **ANN:** `Linear(784, 100, bias=False) → ReLU → Linear(100, 10, bias=False)`.
   - PyTorch default initialisation.
   - Adam, learning rate 1e-3 (constant, no schedule: `ann_schedule = "constant"`), batch 128,
     cross-entropy, 20 epochs.
   - The checkpoint kept is the epoch with the highest validation accuracy (earliest on a tie).
   - How this recipe was chosen (validation data only, seeds 0–2, best validation epoch):

     | Recipe | Validation accuracy per seed (%) | Mean ± sample std |
     |---|---|---|
     | 20 epochs, constant LR (kept) | 97.22, 97.22, 97.30 | 97.247 ± 0.046 |
     | 40 epochs, cosine LR | 97.22, 97.28, 97.28 | 97.260 ± 0.035 |
     | 30 epochs, cosine LR | 97.24, 97.18, 97.24 | 97.220 ± 0.035 |

     The three means are within 0.04 pp of each other, below one sample std, so the sweep does
     not separate them. The existing, cheapest recipe is kept rather than picking a winner
     from noise. The recipe is frozen from here on.
2. **Conversion:** `neurocuda.convert`, strategy `qcfs_if_ft`, `channel_wise=False`.
   - QCFS stage: ReLU becomes QCFS with L = 8 and initial λ = 2.0. 5 epochs, weight learning
     rate 1e-3, λ learning rate 5e-2. The best epoch is selected on validation.
   - IF stage: each QCFS becomes an `IFNeuron` with threshold θ = |λ| + 1e-4 (one scalar for
     the hidden layer).
   - Fine-tuning: 5 epochs of surrogate-gradient BPTT at T_ft = 16 with rate-coded input,
     weight learning rate 1e-3, θ fixed. The best epoch is selected on validation.
   - The converted model must pass `check_target_profile(snn, "spinnaker")`: bias-free,
     Linear + IF only. This is a model-format check, not SpiNNaker execution.

## 4. SNN execution semantics (`neurocuda/temporal.py`)

- **Input encoding (primary):** deterministic rate code. Pixel intensity p ∈ [0, 1]
  produces a spike at step t (t = 0 … T−1) when
  `floor((t+1)p + 1/2) − floor(tp + 1/2) = 1`, computed in float64.
  - Spike amplitude is 1. A pixel emits `floor(Tp + 1/2)` evenly spaced spikes.
  - Values outside [0, 1] raise an error. With MNIST / 255 none occur, so no clipping is
    applied.
- **Hidden IF neuron, per step:** `v ← v + W₁ s_in(t)`; spike `s = [v ≥ θ]`; soft reset
  `v ← v − θ s`. The output to the next layer is the graded spike θ·s.
  - At the start of every sample, v = θ/2.
  - State is reset before and after every batch. Samples are independent.
- **Output decoding:** the output layer is non-spiking. The prediction is
  `argmax_k (1/T) Σ_t (W₂ θ s(t))_k`, the time-averaged output current.
- **Analogue-current reference experiment:** the same converted models, run with the
  constant analogue input x at every step. Reported separately on validation; it is not
  used for selection.

## 5. Timestep selection (fixed before any evaluation)

- **Grid:** T ∈ {4, 8, 16, 32, 64}, evaluated on the 5,000 validation images.
- **Diagnostic only:** T = 128, on validation. It is never selected and never run on the
  test set.
- **Rule:** T* is the smallest T in the grid whose mean validation gap (ANN − SNN with rate
  code, mean over seeds 0, 1, 2) is ≤ 1.0 point.
  - If no T qualifies, T* = 64 and the run reports that the validation target was not met.
  - The test set is then still evaluated once, at T* = 64, and the gate is reported as it
    falls.
- One T* is used for all seeds.

## 6. Independent reference check

`neurocuda/reference.py` is a pure-NumPy IF simulator with the same equations.

- **Exact check:** for each seed, each T in the grid and each encoding, it runs on the first
  512 validation images and is compared spike for spike with a float64 copy of the
  converted PyTorch model. Layer counts and spike shapes are compared first; spikes are only
  compared when both match (no truncation to a common prefix).
- **Reference gate (hard; must pass before any test access):**
  - exactly seeds 0, 1, 2; for each seed exactly one check for each of the 10
    (T, encoding) pairs;
  - 512 samples per check; one IF layer in both implementations, spike shape
    (T, 512, 100); spike elements = T × 512 × 100;
  - 0 float64 spike mismatches;
  - finite outputs (float64 torch, NumPy, float32);
  - max |float64 torch output − NumPy output| ≤ 1e-9. With identical spikes the outputs
    differ only by summation order (about 1e-13 here); 1e-9 leaves margin without hiding a
    real error.
- **Diagnostic (reported, not gated):** prediction agreement between the float32 production
  model and the float64 reference.

## 7. Phases and official-evaluation gates

**develop** (`develop --data-dir DIR --out-dir RUN`): training, conversion, validation
sweep, reference checks, T* selection. CPU only. `RUN` must be a new directory. It saves
`ann_seed{s}.pt`, `snn_seed{s}.pt` and their SHA-256 in `run.json`, plus the reference-gate
verdict.

**evaluate-test** (`evaluate-test --run-dir RUN --data-dir DIR --out-dir NEW
--protocol-sha256 <this file> --approved-commit <commit>`) evaluates the **frozen**
checkpoints of `RUN`; nothing is retrained. Before the test files can be opened, all of
these must hold (every failure is listed):

1. `--protocol-sha256` equals this file's SHA-256 and the hash recorded by `develop`.
2. `HEAD` equals `--approved-commit`, the working tree is clean (no modified, staged or
   untracked files), and `develop` ran at the same commit from a clean tree.
3. `develop` ran on CPU, in `mnist` mode, protocol-conformant, with no overrides and a
   `PROTOCOL` identical to the current one, and recorded `test_set_loaded = false`.
4. No earlier attempt on `RUN` (`OFFICIAL_TEST_ATTEMPT.json` absent); `NEW` does not exist.
5. The training files verify (section 2), their SHA-256 and the dataset fingerprint equal
   the `develop` record, and the recomputed split hashes match.
6. Every checkpoint's SHA-256 matches `run.json`.
7. The reference gate (section 6) passes on the recorded checks **and** on a fresh re-run
   against the frozen checkpoints, and the fresh checks equal the recorded ones.
8. The frozen checkpoints reproduce the recorded validation accuracies exactly (ANN, and SNN
   at T*), and T* recomputed from the recorded validation results equals the recorded T*.

**Durable attempt record:** `NEW/attempt.json` is written before the preflight and updated
to `refused` (with the failures), `test-access`, or `completed` (with results). When the
preflight passes, `RUN/OFFICIAL_TEST_ATTEMPT.json` is created exclusively before the test
files are opened, so each `develop` run can be evaluated on the test set at most once.

## 8. Reporting

`run.json` holds:

- the protocol and any overrides; a run with an override is marked
  `protocol_conformant: false`;
- provenance: git commit and dirty flag, package versions, platform, device;
- data fingerprints and split hashes;
- for every seed: ANN training history, best epoch, conversion statistics (thresholds by
  layer, learning rates), SNN validation accuracy for every T and both encodings, and the
  reference checks;
- aggregate: mean and sample standard deviation (n − 1) across seeds;
- the selection result, with validation gaps by T;
- the checkpoint hashes and the reference-gate verdict.

`attempt.json` (evaluate-test) holds the preflight result, the fresh reference checks, the
test-file hashes and fingerprint, and, when completed: ANN and SNN test accuracy per seed at
T*, mean ± sample std, the gap, and the target verdict.

## 9. What this does not show

- No hardware execution. SpiNNaker deployment of these checkpoints is NC-02.
- No energy figures.
- CPU, float32 PyTorch simulation only.
- Results apply to this architecture, this dataset and these settings only.
