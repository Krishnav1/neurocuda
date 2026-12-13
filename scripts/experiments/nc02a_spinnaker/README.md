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

At each step the unit reconstructs V(τ) = θ/2 + Σ_{k≤τ} W1·a(k) − θ·N(τ−1) exactly. Its hardware hard reset has no effect, because the next tick overwrites V. This changes the network structure, not the arithmetic: the hardware neuron does not hold the integrate-and-fire membrane. The integration is carried by the delay lines.
