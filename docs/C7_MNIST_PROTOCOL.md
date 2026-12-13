# C7 protocol — MNIST 784-100-10 bias-free MLP, ANN to SNN conversion

Status: **draft for owner review. The final test set has not been evaluated.**
Script: `scripts/experiments/mnist_mlp_convert.py`. Its `PROTOCOL` dictionary holds the
same values as this document.

The final test evaluation runs only with `--evaluate-test --protocol-sha256 <SHA-256 of this
file>`. Editing this file changes the hash, so a test run is tied to the exact reviewed text.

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

- **Source:** the official MNIST IDX files. The script reads them directly and checks each
  `.gz` file against its published MD5. The SHA-256 of every file and of the raw
  images and labels is recorded.
- **Train / validation:** the 60,000 training images are split once into 55,000 training
  and 5,000 validation images.
  - The split is a `torch.randperm` permutation with `split_seed = 0`. The same split is
    used for every seed.
  - Disjointness is asserted, and the SHA-256 of both index lists is recorded.
- **Test:** the 10,000 `t10k` images.
  - The files are not opened unless `--evaluate-test` is given.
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
  converted PyTorch model.
  - Recorded: spike mismatches out of the spike elements, total spikes, and the maximum
    absolute output difference.
  - Expected: 0 mismatches.
- **Diagnostic:** prediction agreement between the float32 production model and the
  float64 reference.

## 7. Reporting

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
- after `--evaluate-test` only: ANN and SNN test accuracy per seed, mean ± sample std, the
  gap, and the gate verdict.

Checkpoints are saved as `ann_seed{s}.pt` and `snn_seed{s}.pt`.

## 8. What this does not show

- No hardware execution. SpiNNaker deployment of these checkpoints is NC-02.
- No energy figures.
- CPU, float32 PyTorch simulation only.
- Results apply to this architecture, this dataset and these settings only.
