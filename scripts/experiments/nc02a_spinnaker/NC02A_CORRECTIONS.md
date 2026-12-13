# NC-02A — corrections after independent review (R1–R5)

Status: software only. Nothing has run on SpiNNaker hardware; every sPyNNaker
result below comes from a **virtual board** (mapping and data generation only).
Source references are sPyNNaker / SpiNNFrontEndCommon / spinn_common tag 7.4.1
(sPyNNaker commit `01bfed1f98a7ca3941d204aa5945e7a7a4b3d754`, spinn_common commit
`bc838c18767651d0fb7bb60659f5de87dd60efbf`). Neuron-side paths are under
`neural_modelling/src/neuron/`.

## R1 — Exactness, three separate claims

| Claim | Status | Evidence |
|---|---|---|
| 1. The ideal A1 delay-line construction is mathematically equivalent to the C7 T = 4 soft-reset network | Holds by construction | NEST float64: 0 spike mismatches in 1,320,000 positions; max output difference 2.8e-14 |
| 2. The quantised A1 deployment reproduces float C7 | **No: differences are quantified** | Over 5,000 validation images × 3 seeds: **65,930 hidden-spike differences / 6,000,000 positions** (23,468 / 24,284 / 18,178 per seed). Prediction agreement 99.42 / 99.74 / 99.58%. Accuracy 96.92 / 96.98 / 97.20% (C7: 96.82 / 96.96 / 97.14%) |
| 3. Physical hardware matches the matched fixed-point reference | **Not measured** | This is what NC-02B tests |

The claim-2 numbers were recomputed independently with `stream_reference.py` and match the NC-02A emulator exactly.

Sources of the claim-2 differences (`arithmetic_checks.py`):
- **Weight words.** 16-bit words with LSB 2^-6 (seed 2 hidden excitatory: 2^-7). The maximum weight error is half an LSB. About 6% of the nonzero hidden weights (≈2,400 per receptor; ≈1,260 for seed 2 excitatory) round to word 0.
- **Threshold and V_rest.** Both are rounded to s16.15. The errors are at most 1.5e-5.
- **Self-inhibition.** The soft reset subtracts θ on the inhibitory receptor grid, but the threshold test uses θ in s16.15. The two differ by **−31 / +152 / +199 raw units** (−0.0009 / +0.0046 / +0.0061) for seeds 0/1/2, once per earlier spike. The matched reference includes this.

## R2 — Continuous stream

`stream_reference.simulate` runs the whole network spec over every tick and replicates the sPyNNaker 7.4.1 rules listed in its module docstring. The hardware jobs build their PyNN network from the same spec object.

**Residual activity is expected.** After the intended window, the delayed input copies keep arriving for T−1 more ticks, so the hidden unit evaluates a sliding partial sum. Residual hidden spikes are therefore possible at offsets T+1 … 2T−1 from the sample start.
- Observed: offsets 5, 6, 7 only; none later.
- 100 NC-02B images: 1,582 / 1,682 / 1,589 residual spikes (window: 9,458 / 9,879 / 9,442).
- 5,000 validation images: 80,552 / 84,116 / 81,020 (window: 469,263 / 492,206 / 471,318). That is about 17% extra hidden spikes.
- Residual spikes never reach their own readout. The output after the readout tick is non-zero on 549–552 ticks per 100 images. The output never spikes: the maximum |V| is 0.3% of its threshold.

**Spacing bound (conservative, proved under the stated assumptions).** Let s be a sample's first input tick. Its input spikes occupy ticks s … s+T−1. Delays 1..T put copies on s+1 … s+2T−1. A hidden spike needs excitatory input in its own tick, because V_rest = θ/2 < θ and the unit is memoryless; so the last possible hidden spike is at s+2T−1. Its self-inhibition, with delays up to T−1, reaches s+3T−2. The next sample's first evaluation tick is s+P+1, and it reads inhibition and inputs from ticks ≥ s+P+1−T. Two conditions follow:
- no stale inhibition: s+3T−2 < s+P+1, i.e. **P ≥ 3T−2**;
- no stale input copies: s+2T−1 < s+P+1, i.e. P ≥ 2T−1.

The readout at s+T+1 reads hidden spikes from s+1 … s+T only, which needs P ≥ 2T−1. Ring-buffer totals cannot exceed the worst-case bound for any binary stream, because a source spikes at most once per tick (R4). So **P ≥ 3T−2 = 10** is sufficient for T = 4.
- **Tightness:** the witness network (`stream_checks.tightness_witness`) is contaminated at P = 3T−3 and clean from 3T−2, for T = 2, 3, 4, 6, 8.
- **Frozen weights, 100 NC-02B images:** contaminated at P ≤ 9 (P = 9: 25 / 42 / 37 window-spike mismatches); clean for P = 10 … 16.
- **Planned P = 16:** margin of 6 ticks. Full traces are identical to each sample simulated alone, which applies because P ≥ 3T.

**Verification at P = 16.**
- 100 images × 3 seeds: 0 window-spike, readout or prediction mismatches against the isolated emulator; 0 samples differing from their stand-alone simulation (intended quantities and full traces); 0 saturated slots; 0 late-skipped synapses.
- Adversarial binary inputs, all at P = 10 and P = 16 with 0 mismatches and 0 saturation (frozen weights, 3 seeds): all pixels every step; all pixels at the last step only; alternating all-on/all-off; random density 0.5; the 200 most excitatory pixels every step.
- 60 random synthetic networks at P = 3T−2 (T ∈ {1, 2, 3, 4, 6, 8}, weights up to several θ): 0 failures.
- No spacing was tuned on the test set. Only validation images and synthetic inputs were used.

## R3 — Readout timing, frozen before any hardware run

**Derived from source:**
- `c_main.c timer_callback`: `time++` (the first tick is 0), then ring-buffer slot `time` → neuron input (`neuron_transfer`), then the neuron update with that input.
- `neuron_impl_standard.h`: `v`, `gsyn_exc` and `gsyn_inh` are recorded **before** the state update in the same tick. So the recorded v at tick n is the state left by tick n−1, and gsyn at tick n is tick n's input.
- `synapses.c process_fixed_synapses`: a spike sent in tick n is written to slot n + delay. The key carries the colour of tick n, so a packet processed late still lands in the right slot. Synapses with delay ≤ the lateness are skipped and counted.
- `spike_source_array_vertex.py`: spike time t ms → tick ceil(floor(1000·t)/1000) = t.

**Frozen convention** (`stream_reference.A1Layout`), sample b with start s = 1 + 16·b:

| Quantity | Tick (sPyNNaker recording) |
|---|---|
| Input spikes of step t | s + t |
| Hidden spike of step τ (recorded at the tick it occurs) | s + τ + 1 |
| Output `gsyn_exc − gsyn_inh` = Σ_τ θ·W2·s(τ) | s + T + 1 = s + 5 |
| Output `v` = the same value (memoryless, V_rest = 0) | **s + T + 2 = s + 6** |

**NEST vs sPyNNaker.** The NEST multimeter records V after the update of step t, so the NEST prototype read the output at s + T + 1. sPyNNaker records V before the update, so the same value appears at s + T + 2. The hidden spike ticks agree (s + τ + 1 in both). The reference checks `v[s+6] == gsyn[s+5]` for every sample (true for all 300).

NC-02B uses both recorded values and requires them to agree. **No other readout offset may be searched after hardware results are seen.**

## R4 — Arithmetic and resources

**On-chip derived values (exact).**
- R = kdivk(1024, 1024) = 1.0.
- exp_TC = expk(−kdivk(32768, 1024) = −32.0) = 0. The raw argument is −1,048,576 < −340,695, so this is the saturation branch of `stdfix-exp.c`.
- T_refract = lif_ceil_accum(0) = 0.
- Delta scale = kdivk(1.0, 1.0) = 1.0.

**Worst-case ring-buffer totals from the individually rounded words.**
- In any slot, an input contributes at most T words (one per delay), a hidden unit at most T−1 self-inhibition words or T output words.
- Largest worst-case totals: 32,292 words for seed 2 hidden excitatory (shift 8) and 30,196 for seed 2 output inhibitory, against 65,535. Saturation is impossible; the margin is ≥ 2.0×.
- Output V can reach at most 1.0e7 raw (≈310), against a threshold of 60,000. The output cannot spike, and there is no s16.15 overflow.

**Toolchain data check (`a1_virtual_check.py`, virtual board, 3 seeds).** The data-spec database the toolchain generated for each of the 11 population cores was read back and compared:
- ring-buffer shifts [9, 9] / [9, 9] / [8, 9] (hidden) and [9, 9] (output), equal to the reference;
- spike-buffer size 1024 and drop_late = 0;
- the non-zero raw neuron parameters (θ, θ/2, τm, cm, ts) present. Zero-valued parameters are trivially "found" and prove nothing;
- **all 317,900 synaptic words present with the exact reference encoding** (weight | delay | receptor | index), 0 missing, for every seed;
- the toolchain's S16.15 encoder equals the reference encoder on the edge values.

**Toolchain constraint found (fixed before any hardware run).** sPyNNaker 7.4.1 sizes a FromList row by the *whole* target population, ignoring `neurons_per_core`, and allows ≤ 256 synapses per row. A single projection carrying all four delays was rejected (276 > 256). Delays are now grouped so that (delays per projection) × (target size) ≤ 256: 2 delays per input→hidden projection and all 4 for hidden→output. The arithmetic is unchanged. Each input spike now costs 4 rows per hidden core.

**Resources** (seed 0; NC-02B 100-image run; 10 hidden neurons per core; time_scale_factor 10):

| Item | Value | Source |
|---|---|---|
| Application cores | 12 (1 input, 10 hidden, 1 output), all on chip (0, 0) | virtual placement |
| System cores placed by the toolchain | 49 (48 ExtraMonitorSupport, one per chip; 1 DataSpeedUpPacketGather) | virtual placement |
| Monitor cores | plus 1 SC&MP monitor core per chip, reserved by the machine and not placed | SpiNNaker-1 architecture |
| SDRAM | hidden 1,884 KB/core, input 841 KB, output 166 KB; chip (0, 0) total 20.8 MB of 120.6 MB | toolchain report |
| Routing entries | 11 on chip (0, 0) (limit 1023) | toolchain report |
| Synapses | 317,900 (input→hidden 313,600; hidden→output 4,000; self-inhibition 300) | spec |
| Input packets per tick | max 209 (NC-02B set); max 272 over all 5,000 validation images | stream reference |
| Hidden packets per tick | max 40 / 43 / 37, including residual spikes | stream reference |
| Hidden core, per tick | ≤ 841 rows and ≤ 8,378 synaptic words (5,000-image max: 1,088 rows, 10,880 words); mean 1,031 words | stream reference |
| Output core, per tick | ≤ 88 rows, ≤ 1,760 words | stream reference |
| Residual share of workload | about 17% of hidden spikes. About 0.2% of hidden-core words (self-inhibition) and about 15% of output-core words | stream reference |
| Recording | hidden spikes 100 bits/tick; output v, gsyn_exc and gsyn_inh 10 × 3 words/tick; 1,601 ticks | spec |

**Per-core timing is NOT verified.** The cycle costs below are assumptions, not measurements:
- about 10–20 cycles per synaptic word;
- about 300–800 cycles per row (DMA plus lookup plus callback);
- 200 MHz ARM968.

Worst NC-02B hidden-core tick: 841 rows × 300–800 + 8,378 × 10–20 ≈ 0.34–0.84 M cycles ≈ 1.7–4.2 ms. That **exceeds a 1 ms tick**, so real-time (time_scale_factor 1) operation is not claimed. With time_scale_factor 10 (10 ms per tick, 2 M cycles) the estimate leaves 2.4–5.9× margin.

Only hardware provenance can confirm this. NC-02B gates on zero timer overruns, zero late, skipped or lost packets, and zero background-queue overloads; S7 measures the load directly. A successful virtual mapping says nothing about timing.

## R5 — Legacy backend and the isolated A1 path

- `neurocuda/backends/spinnaker.py` is unchanged and must not be used for NC-02B. Its six defects are listed in `README.md`.
- The isolated path is `stream_reference.a1_spec` → `spinnaker_build.build`. One `NetSpec` drives both the hardware network and the reference.
- `spinnaker_build` refuses to label a run physical unless the toolchain reports a transceiver *and* `virtual_board` is off. It refuses to compare results from a sPyNNaker version other than 1!7.4.1 without a compatibility review.
- `make_matched_reference.py` (window-only, isolated samples) is superseded for NC-02B by the stream reference. Its windows and outputs are identical.

## Reproduce

```
python stream_checks.py   nc02a_inputs.npz stream_checks.json      # numpy, about 90 s
python arithmetic_checks.py nc02a_inputs.npz arithmetic_checks.json
# sPyNNaker 1!7.4.1 venv, HOME containing .spynnaker.cfg with virtual_board = True, version = 5
python a1_virtual_check.py nc02a_inputs.npz {0,1,2} a1_virtual_check_s{seed}.json
pytest tests/test_nc02a_stream.py tests/test_nc02a_semantics.py
```
