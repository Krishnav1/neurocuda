# Historical notice — hub model cards

*Added in the documentation audit of 2026-12-13, against commit `6f575b3`.*

The model cards in this folder (`*/README.md`, `*/model_info.json`, `*/config.json`) are **historical records**, kept unchanged.

- They were generated from the `MODEL_REGISTRY` in `neurocuda/hub.py` by `scripts/upload_to_huggingface.py`.
- Some of them may have been uploaded to HuggingFace (`Krishnav1234`). The 2026-12 review could not independently confirm what is on HuggingFace.
- **The accuracy, sparsity and energy figures in these cards are not validated benchmarks.**

## Statements in every card that are incorrect

- "Accuracy was measured on the full test set with ≥3 seeds (where noted)". Several underlying scripts evaluate on test subsets (for example 2,000 N-MNIST images), most records come from one seed, and several used test-set selection.
- "binary IF/LIF spikes". IF neurons emit `spike × threshold`, i.e. graded amplitudes.
- The repository URL `github.com/neurocuda/neurocuda`. The repository is `github.com/Krishnav1/neurocuda`.

## Known evidence per card

| Card | Recorded figure | What the evidence shows |
|---|---|---|
| `neurocuda_cnn-nmnist-snn` | SNN 99.88% ± 0.02% (3 seeds), ANN 99.70% | Evaluated on a 2,000-image N-MNIST test subset. The best fine-tuning epoch was chosen on that subset, and the three runs share one ANN checkpoint. The "Loihi 2 simulator" validation listed on the card has no committed artifact. |
| `neurocuda_robotics-perception-snn` | SNN 99.95%, 13.02 µJ, "49% energy reduction" | Single run on a 2,000-image test subset. The gap is computed against a hard-coded ANN value of 99.70%. 13.02 µJ is an analytical estimate, not a measurement. "49%" comes from an incorrect formula and is **withdrawn**. |
| `neurocuda_resnet18-cifar10-snn` | SNN 94.61% ± 0.14% (3 seeds), status "production" | 94.61% is derived (95.56 − 0.95), not measured, and ± 0.14 is the std of the gap. `hub.load()` raises `NotImplementedError` for this model. |
| `neurocuda_strongcnn-cifar10-snn` | ANN 80.4%, SNN 74.3%, gap 6.0%, 4.8M params, T=16 | The record (examples/final_results.json, results/ground_truth.md) gives 9,984 test images, 1 seed, T=64, 3.7M params and a gap of 6.05 (6.1 rounded). `hub.load()` raises `NotImplementedError`. |
| `neurocuda_mlp-mnist-snn` | SNN 97.4%, ANN 97.8%, "no FT" | No committed artifact for 97.4%. Other records give 96.87 / 96.72 / 96.69 (1 seed each). The export script uses the fine-tuning strategy (`qcfs_if_ft`), so "no FT" is incorrect. |
| `neurocuda_dqn-cartpole-snn` | best "100%", mean 19% ± 26% (7 seeds), 17,922 params, "BPTT FT" | No committed output supports these figures, and the seed count conflicts (5 in the earlier README, 7 here). A 4→128→128→2 MLP has 17,410 parameters. |
| `neurocuda_lif-dqn-cartpole-snn` | "100% solved", 68.5% sparsity, "Direct LIF BPTT" | The only CartPole exporter in `scripts/export_hub_models.py` (`export_cartpole_dqn_snn`) is labelled "direct LIF training". It actually trains a ReLU ANN and copies its weights into a LIF network, with no fine-tuning step. It then **returns the constants 100.0 and 68.5 without evaluating them**, and these match the figures on this card. They are not measurements. The parameter count is also 17,410, not 17,922. |
| `neurocuda_sew-resnet-cifar10-snn` | 67.7% (T=8), "expected to reach 85%+" | examples/sew_results.json records `best_val` 67.66 on 9,984 images, 1 seed, best epoch on test, with `T_train`: 4. The "85%+" expectation is speculation. `hub.load()` raises `NotImplementedError`. |

## Planned fixes

Correcting the registry, the card generator and the HuggingFace cards themselves requires code changes, which are deferred to milestone **NC-01B**. These historical files will not be overwritten. Any regenerated cards will be versioned separately.

Full status of every claim: [docs/EVIDENCE_STATUS.md](../../docs/EVIDENCE_STATUS.md).
