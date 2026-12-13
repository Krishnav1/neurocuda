# NC-02A — SpiNNaker-1 feasibility prototype (software only)

Status: feasibility research. Nothing here has run on SpiNNaker hardware.

It uses the frozen C7 checkpoints, verifying each one's SHA-256 against `run.json` first. Only the MNIST *training* files are read, for the C7 validation split. The test set is never opened.

| File | Purpose | Environment |
|---|---|---|
| `semantics.py` | Bit-level emulation of sPyNNaker 7.4.1 arithmetic (s16.15 state, 16-bit weight words, ring-buffer shift and saturation, `>=` threshold, IF_trunc_delta / IF_curr_delta updates) and the deployment options A1, A2, B1 and C | numpy |
| `common.py` | Hash-verified frozen weights; the C7 validation split | repository env (torch) |
| `run_emulation.py` | Each option on the 5,000 validation images per seed | repository env |
| `export_inputs.py` | Writes weights, validation images and the predetermined NC-02B image set to a numpy-only `.npz` | repository env |
| `nest_prototype.py`, `nest_checks.py` | Independent NEST 3.10 check: synthetic single-neuron and small-network tests, then the frozen MLP | `pip install nest-simulator` |
| `spinnaker_virtual_map.py` | Maps the A1 network on a *virtual* 48-chip SpiNN-5 board with sPyNNaker 7.4.1 (no hardware) | `pip install sPyNNaker`; `.spynnaker.cfg` with `virtual_board = True`, `version = 5` |
| `make_matched_reference.py` | Expected bit-level spikes and outputs for the proposed NC-02B run | numpy |

Option A1 is the finite-horizon construction. The C7 soft-reset integrate-and-fire neuron is re-expressed for T = 4 using built-in sPyNNaker models only:
- a memoryless `IF_curr_delta` unit (tau_m = cm = 2^-5 ms, V_rest = θ/2, tau_refrac = 0);
- delay lines d = 1..T from the inputs;
- a self-inhibitory projection of weight θ with delays 1..T-1.

In ideal arithmetic the unit reconstructs V(τ) = θ/2 + Σ_{k≤τ} W1·a(k) − θ·N(τ−1) at each step. Its hardware hard reset has no effect, because the next tick overwrites V. This changes the network structure, not the arithmetic: the hardware neuron does not hold the integrate-and-fire membrane. The integration is carried by the delay lines.

## Exactness: three separate claims (NC-02A review correction R1)

1. **Mathematical equivalence (ideal arithmetic).** The finite-horizon A1 construction reproduces the C7 soft-reset network exactly for T = 4. This is a property of the construction. NEST (float64, no weight quantisation) confirms it with 0 spike mismatches on the frozen MLP.
2. **Quantisation differences (fixed point vs float C7).** These are not zero. They come from 16-bit weight words (LSB 2^-6 or 2^-7; about 6% of the small hidden weights round to word 0), s16.15 rounding of θ and V_rest, and the self-inhibition weight θ held on the inhibitory receptor grid (−31, +152, +199 raw units from the threshold for seeds 0/1/2).
   - On 5,000 validation images × 3 seeds, A1 has **65,930 hidden-spike differences out of 6,000,000 positions** (1.10%) against float C7.
   - Prediction agreement is 99.42 / 99.74 / 99.58%.
   - The quantised deployment is **not** bit-exact against float C7.
3. **Hardware vs matched fixed-point reference.** This is what NC-02B measures: physical SpiNNaker output against `stream_reference.py`, which replicates the sPyNNaker 7.4.1 fixed-point rules tick by tick. Nothing in this folder has measured it yet.

## Corrections added after review (R2–R5)

| File | Purpose | Environment |
|---|---|---|
| `stream_reference.py` | Continuous tick-by-tick fixed-point reference for any `NetSpec`. It covers all delay copies, recurrent delays, residual activity, start-up and drain ticks, ring-buffer saturation, late-packet skips and per-core synaptic workload. It also builds the A1 `NetSpec` and freezes the readout timing | numpy |
| `stream_checks.py` | R2 verification: 100 NC-02B images × 3 seeds, spacing sweep, adversarial sequences, the tightness witness for P ≥ 3T−2, random networks, and all 5,000 validation images | numpy |
| `arithmetic_checks.py` | R4: rounding of θ, V_rest and the self-weight; worst-case slot totals from the rounded words; output-threshold margin | numpy |
| `spinnaker_build.py` | R5: the isolated deployment path (NetSpec → PyNN), version gate, virtual/physical detection, a toolchain data check against the generated data-spec database, raw extraction, provenance | sPyNNaker 7.4.1 |
| `a1_virtual_check.py` | R4: the exact A1 NetSpec through sPyNNaker on a virtual board, followed by the toolchain data check | sPyNNaker 7.4.1 |
| `NC02A_CORRECTIONS.md` | R1–R5 write-up with derivations and numbers | – |

## Legacy backend (`neurocuda/backends/spinnaker.py`): do not use for NC-02B

It is left unchanged. Its known defects:
1. Poisson inputs at a constant 50 Hz; `input_rates` is never applied.
2. Leaky `IF_curr_exp` with biological defaults, a hard reset and no v0 = θ/2.
3. Unscaled weights, rounded to float16.
4. Signed weights placed in one excitatory projection: sPyNNaker stores |w|, so every negative weight silently becomes excitatory. On a virtual board its script still printed `NEUROCUDA_SPINNAKER_SUCCESS`.
5. Readout is the argmax of spike counts, with no reset between samples.
6. Unsourced energy constants and an incorrect "8-bit signed weights" description.

NC-02B uses `spinnaker_build.py` with `stream_reference.a1_spec` instead. The legacy backend stays as it is until a separately reviewed replacement exists.
