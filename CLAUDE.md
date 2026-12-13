# CLAUDE.md — NeuroCUDA

## PRIME DIRECTIVE — HONESTY RULES (read before every task)

1. **A failed run is a bug, never a "finding."** If a published method produces bad results, your implementation is broken. Investigate. Do not claim you discovered the method doesn't work.
2. **Full test set only.** CIFAR-10 = 10,000 images. Never report 500-image subsets as results.
3. **≥3 seeds.** Every number is mean ± std. Single runs are not results.
4. **Label hardware precisely.** "Loihi 2 simulator validated against Lava" — never "Loihi 3" or "silicon" unless physically run on it.
5. **Gate failure = STOP.** Do not proceed. Do not relabel the target.
6. **Report failures first.** "Gate 2 FAILED. Cause: X. Options: Y."
7. **No marketing language.** No "world-class," "nobody has done this," "🔥." Just measurements.

## WORK RULES — How Claude Must Work (read before every task)

### Rule 1: NEVER say "done" until it's TESTED
- If you write code, you MUST run it and show the output.
- If you can't test something (needs GPU, needs ROS2, needs hardware), SAY SO CLEARLY.
- Label: "✅ Tested and working" vs "🔲 Code written, not tested (needs X)"
- Never say "all done" when tests fail or when you skipped testing.

### Rule 2: Complete ONE thing before starting another
- Finish the current task → Test it → Commit → Then move to next.
- Don't open 5 threads and leave them all half-finished.
- If blocked on something (like a download), state what you're waiting for and do something useful in parallel.

### Rule 3: Commit AFTER completion, not before
- Only commit when: code is written + tested + verified.
- Commit message must describe what was TESTED, not just what was written.
- If you can't test, the commit message must say "UNTESTED" at the start.
- Author is always Krishna Varma. No Co-Authored-By.

### Rule 4: Think before you act
- Before writing code, explain in simple words: what you're doing, why, and how you'll test it.
- If multiple approaches exist, pick the best one and explain why.
- If you're stuck, say so. Don't pretend something works.

### Rule 5: Explain in simple words
- After any task, explain what happened in 2-3 simple sentences.
- No technical jargon unless the user asks for it.
- "I built X. I tested it with Y. The result was Z. Next step is W."

### Rule 6: Don't make shortcuts
- Need ROS2? Install it properly or say you can't. Don't build a "simulated" version and call it done.
- Need GPU? Use GPU or say it's CPU-only. Don't fake results.
- Need to test 3 seeds? Run 3 seeds. Don't run 1 and extrapolate.

## Project Identity

**NeuroCUDA is a systems/tooling contribution.** An experimental Python ANN→SNN conversion and deployment framework (use the source tree; the published PyPI 0.2.0 predates it and has known import/dependency limitations): it converts PyTorch models to spiking networks, runs them on software backends (GPU, CPU, an in-house Loihi-style simulator), and generates code or scripts for Loihi 2 (Lava), SpiNNaker, BrainScaleS-2 and FPGA. Execution of converted models on neuromorphic hardware is not demonstrated by the available evidence.

**Goal:** Build an honest, working seed. NOT beat SOTA accuracy. NOT claim novel science.

## Current State (documentation audit against commit 6f575b3, 2026-12-13)

No result in this repository is a validated benchmark. See results/LEDGER.md and
docs/EVIDENCE_STATUS.md. Historical records — do NOT cite as results:
- Evaluation quality varies by record (subset vs full test set, seeds, test-set selection, provenance).
- MLP/MNIST: SNN 97.4% (no artifact), 96.87% (results/compare_snntoolbox_mlp_mnist.json),
  96.72% / 96.69% (results/lava_gate_l2.json) — 1 seed each, conflicting
- StrongCNN/CIFAR-10: ANN 80.4%, SNN 74.3% (9,984 images, 1 seed, test-selected)
- SEW-ResNet/CIFAR-10: 67.7% (9,984 images, 1 seed, best epoch on test; T recorded inconsistently)
- ResNet/CIFAR-10 (examples/resnet_pipeline.py): ANN 92.1%, SNN 70.1% (768 images, 1 seed)
- ResNet-18 SNN "94.61% ± 0.14%": historical derived figure (95.56 − 0.95), not measured.
  A separate single-seed run recorded 87.34% (results/gate5_seed0_T32.txt). Neither is validated.
- N-MNIST "99.88% ± 0.02%": 2,000-image subset, shared ANN checkpoint, test-set selection

### Established (software only, narrow)
- BN folding is exact for an adjacent Conv2d→BatchNorm2d pair
- Official nir.NIRGraph export/import round trip for Linear + IF/LIF MLPs
- Portable tests: 76 passed, 2 skipped (CPU; excludes test_compiler.py, test_loihi_bitaccurate.py)

### Hardware
- The available evidence does not show any NeuroCUDA-converted model running on a neuromorphic chip.
- SpiNNaker-1: a typed summary (rEPORT 1/job420186_result.txt) reports that a hand-written
  PyNN test network (two spike-source inputs, two output neurons) ran in jobs #420186
  (2026-07-17) and #420148 (2026-07-13). Original logs and run.py were not available to the
  2026-12 review. Not compiler output.
- Loihi: in-house fixed-point simulator only; no execution with Lava or on physical Loihi is demonstrated by the available evidence.
- BrainScaleS-2: earlier "chip 57" claim unverified; generated script cannot run (placeholders).
- FPGA: RTL incomplete (no synapses); no synthesis report or bitstream found in the repository.
- Energy: no verifiable physical energy measurements found in the reviewed repository; figures are analytical
  estimates; the "49% reduction" figure is withdrawn (incorrect formula).

### Known Bugs (NC-00 probes P1–P14; fixes belong to NC-01C / NC-01D)
- compile() ignores T/calibrate/percentile; Loihi compile mutates caller weights
- convert() IF evaluation runs 1 step on static data; best checkpoint chosen on test_loader
- Threshold transfer misaligned; shared activation modules become one stateful IF
- neurocuda/qcfs.py QCFS has no STE (zero gradient); models.QCFS uses an STE. The earlier
  "λ frozen at ~1.0" bug is recorded as fixed (separate λ learning rate) in
  results/gate3_results.md; not independently re-verified
- finetune() crashes (backward through graph twice); reproduce.py energy formula wrong
- SpiNNaker / BrainScaleS-2 / Lava generators not functionally equivalent
- Weight normalization: destroys ANN accuracy (implementation error)
- "Spike-density trap" and "QCFS non-generalization" are bugs, not discoveries

## The Gates

### GATE 1 — Ground Truth
Re-measure everything on full test set, 3 seeds. Produce honest baseline table.

### GATE 2 — Fix Base ANN
Train ResNet-18 on CIFAR-10 to ≥93% (solved problem, standard recipe).

### GATE 3 — Fix Converter (QCFS)
Initialize from pretrained ANN. Separate higher LR on λ. Gap ≤5%.

### GATE 4 — Re-test Methods
Re-run per-channel, SPIKE-NORM, weight-norm on fixed pipeline.

### GATE 5 — NeuroBench
Standard-format, multi-seed, multi-backend reporting.

### GATE 6 — Ship
Clean README, reproducible benchmarks, honest paper.

## NON-Goals
- Do NOT chase SOTA accuracy
- Do NOT claim physical silicon without physical silicon
- Do NOT describe bugs as discoveries
- Do NOT add scope until Gates 1-6 pass

## Reporting Format
After each gate:
```
GATE N — PASS/FAIL
Headline: <metric> = <mean> ± <std> (3 seeds, full test set)
Target: <target>
Changes: <1-3 bullets>
Surprises: <honest>
Verified: YES/NO
Next: YES/NO — if NO, why
```