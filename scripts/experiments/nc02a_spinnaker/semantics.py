"""NC-02A: bit-level emulation of sPyNNaker 7.4.1 arithmetic for the frozen C7 MLP.

Every rule below is taken from the sPyNNaker 7.4.1 sources (tag 7.4.1,
commit 01bfed1f98a7ca3941d204aa5945e7a7a4b3d754) and the installed 7.4.1 wheel:

* state, thresholds and parameters are s16.15 fixed point (REAL = accum); floats
  are encoded with round-half-even (spinn_front_end_common DataType.S1615);
* synaptic weights are 16-bit unsigned magnitudes, sign given by the receptor
  (excitatory / inhibitory). Encoding: q = rint(|w| * 2**(15 - shift)) & 0xFFFF
  (synapse_dynamics_static.py), decoded as q << shift in s16.15
  (synapse_row_convert_weight_to_input);
* shift per receptor = ceil(log2(max_summed_weight)), +1 if 2**shift <= max
  (PopulationVertex.get_ring_buffer_shifts);
* the per-timestep ring buffer of a receptor is uint16 and saturates at 0xFFFF
  (synapses.c, synapses_saturation_count);
* threshold test is V >= threshold (threshold_type_static.h);
* IF_trunc_delta: V += I*R (R = tau_m/cm), V clamped to >= V_reset, hard reset to
  V_reset on a spike (neuron_model_if_trunc.h);
* IF_curr_delta: V = a - exp_TC*(a - V_prev), a = I*R + V_rest (neuron_model_lif_impl.h);
  with exp_TC == 0 the neuron is memoryless: V = I*R + V_rest.

All arithmetic is exact integer arithmetic in units of 2**-15 (the s16.15 LSB).
Assumptions that a physical run must confirm are listed in ASSUMPTIONS.
"""
from __future__ import annotations

import math

import numpy as np

LSB = 2.0 ** -15
U16 = 0xFFFF
S1615_MAX_UNITS = (2 ** 31) - 1

ASSUMPTIONS = [
    "exp_TC = expk(-ts/tau_m) is exactly 0 for tau_m = cm = 2**-5 ms, ts = 1 ms (memoryless IF_curr_delta)",
    "kdivk(tau_m, cm) is exactly 1.0 when tau_m == cm are equal powers of two (R = 1)",
    "tau_refrac = 0 gives T_refract = 0 (no refractory step), as lif_ceil_accum(0) = 0",
    "delta-input scale factor 1/ts is exactly 1 for ts = 1 ms",
    "no spike packets are dropped or late (drop_late_spikes / provenance must show 0)",
]


def s1615_units(x) -> np.ndarray:
    """Encode floats as s16.15 integers (round half to even, like Decimal round in DataType)."""
    return np.round(np.asarray(x, dtype=np.float64) / LSB).astype(np.int64)


def ring_buffer_shift(max_summed_weight: float) -> int:
    """sPyNNaker PopulationVertex.get_ring_buffer_shifts for one receptor."""
    w = float(max_summed_weight)
    p = 0 if w <= 0 else int(math.ceil(max(0.0, math.log2(w))))
    if 2 ** p <= w:
        p += 1
    return p


def quantize(magnitudes: np.ndarray, shift: int) -> np.ndarray:
    """16-bit weight words for non-negative magnitudes; raises instead of wrapping (& 0xFFFF)."""
    q = np.rint(np.asarray(magnitudes, dtype=np.float64) * 2.0 ** (15 - shift)).astype(np.int64)
    if q.max(initial=0) > U16:
        raise OverflowError(f"weight word overflow for shift {shift}: max word {q.max()} > 65535 "
                            "(sPyNNaker would silently wrap with & 0xFFFF)")
    return q


class Receptor:
    """One receptor (excitatory or inhibitory) of a post population: words, shift, saturation."""

    def __init__(self, magnitudes: np.ndarray, shift: int):
        self.shift = int(shift)
        self.words = quantize(magnitudes, self.shift)       # (post, pre) int64
        self.saturations = 0

    def tick(self, counts: np.ndarray) -> np.ndarray:
        """Ring-buffer total for one timestep, in s16.15 units. counts: (B, pre) spike counts."""
        total = counts.astype(np.int64) @ self.words.T      # (B, post), exact
        sat = total > U16
        self.saturations += int(sat.sum())
        return np.minimum(total, U16) << self.shift

    def effective(self) -> np.ndarray:
        return self.words * (2.0 ** (self.shift - 15))


def split_signed(w: np.ndarray):
    return np.clip(w, 0, None), np.clip(-w, 0, None)


# ---------------------------------------------------------------- float64 references
def c7_float(w1, theta, w2, a):
    """C7 semantics (soft reset, v0 = theta/2, graded spikes), float64. a: (T, B, 784)."""
    T, B = a.shape[:2]
    v = np.full((B, w1.shape[0]), theta / 2.0)
    spikes = np.zeros((T, B, w1.shape[0]), dtype=bool)
    out = np.zeros((B, w2.shape[0]))
    for t in range(T):
        v = v + a[t] @ w1.T
        s = v >= theta
        v = v - theta * s
        spikes[t] = s
        out += (theta * s) @ w2.T
    return out / T, spikes


def hard_reset_float(w1, theta, w2, a, v_reset=0.0, floor=True, leak=0.0):
    """Built-in-style IF: hard reset to v_reset; optional clamp at v_reset (IF_trunc_delta);
    optional per-step leak toward v_reset (IF_curr_delta with large tau, gain-compensated)."""
    T, B = a.shape[:2]
    v = np.full((B, w1.shape[0]), theta / 2.0)
    spikes = np.zeros((T, B, w1.shape[0]), dtype=bool)
    out = np.zeros((B, w2.shape[0]))
    for t in range(T):
        v = v + leak * (v_reset - v) + a[t] @ w1.T
        if floor:
            v = np.maximum(v, v_reset)
        s = v >= theta
        v = np.where(s, v_reset, v)
        spikes[t] = s
        out += (theta * s) @ w2.T
    return out / T, spikes


# ---------------------------------------------------------------- fixed-point hardware variants
class Bounds:
    """max_expected_summed_weight per receptor (float, in weight units)."""

    def __init__(self, hid_exc, hid_inh, out_exc, out_inh):
        self.hid_exc, self.hid_inh, self.out_exc, self.out_inh = hid_exc, hid_inh, out_exc, out_inh

    def shifts(self):
        return {k: ring_buffer_shift(v) for k, v in vars(self).items()}


def worst_case_bounds(w1, theta, w2, T, unrolled):
    """Bounds that can never saturate for binary inputs and binary hidden spikes."""
    p1, n1 = split_signed(w1)
    p2, n2 = split_signed(theta * w2)
    k = T if unrolled else 1
    hid_inh = k * n1.sum(axis=1).max() + ((T - 1) * theta if unrolled else 0.0)
    return Bounds(k * p1.sum(axis=1).max(), hid_inh, k * p2.sum(axis=1).max(), k * n2.sum(axis=1).max())


def unrolled_exact(w1, theta, w2, a, bounds: Bounds):
    """Option A1: built-in IF_curr_delta made memoryless (exp_TC = 0, R = 1, V_rest = theta/2),
    fed through delay lines d = 1..T so that at the evaluation tick of step tau it receives
    sum_{k<=tau} W1 a(k) plus self-inhibition theta * N(tau-1) (delays 1..T-1). In ideal
    arithmetic this equals the soft-reset IF membrane at every step (mathematical
    equivalence of the construction); the hard reset of the hardware neuron has no effect
    because the next tick overwrites V. This function evaluates the *quantised* version
    (16-bit weight words, s16.15 threshold and V_rest, self-inhibition on the inhibitory
    receptor grid), which is not bit-exact against float C7. Output: memoryless unit with
    delay lines 1..T summing theta*W2*s(k) at one readout tick (no threshold).
    It covers the intended T-step window of isolated samples only; the continuous tick
    stream (residual activity, spacing) is modelled by stream_reference.py."""
    T, B = a.shape[:2]
    sh = bounds.shifts()
    p1, n1 = split_signed(w1)
    ex = Receptor(p1, sh["hid_exc"])
    ih_in = Receptor(n1, sh["hid_inh"])
    self_inh = quantize(np.array([theta]), sh["hid_inh"])[0]   # same receptor, same grid
    v_rest, thr = s1615_units(theta / 2.0), s1615_units(theta)
    cum = np.zeros(a.shape[1:], dtype=np.int64)
    n_spk = np.zeros((B, w1.shape[0]), dtype=np.int64)
    spikes = np.zeros((T, B, w1.shape[0]), dtype=bool)
    sat_inh = 0
    for t in range(T):
        cum += a[t].astype(np.int64)
        e = ex.tick(cum)
        inh_total = (cum @ ih_in.words.T) + self_inh * n_spk      # one ring-buffer slot
        sat_inh += int((inh_total > U16).sum())
        i = np.minimum(inh_total, U16) << sh["hid_inh"]
        v = v_rest + e - i
        s = v >= thr
        spikes[t] = s
        n_spk += s
    p2, n2 = split_signed(theta * w2)
    oe, oi = Receptor(p2, sh["out_exc"]), Receptor(n2, sh["out_inh"])
    counts = spikes.sum(axis=0)
    v_out = oe.tick(counts) - oi.tick(counts)
    sats = {"hid_exc": ex.saturations, "hid_inh": sat_inh, "out_exc": oe.saturations, "out_inh": oi.saturations}
    return v_out * LSB / T, spikes, sats, sh


def native_soft_reset(w1, theta, w2, a, bounds: Bounds):
    """Option A2: custom soft-reset IF binary (not built-in): V += I; spike if V >= theta;
    V -= theta; V0 = theta/2, s16.15. Output: IF_trunc_delta integrator (R = 1, threshold
    never reached, V_reset far below any reachable value)."""
    return _stateful(w1, theta, w2, a, bounds, mode="soft")


def trunc_hard_reset(w1, theta, w2, a, bounds: Bounds, v_reset=0.0):
    """Option B1: built-in IF_trunc_delta hidden layer (hard reset to v_reset, clamp at v_reset)."""
    return _stateful(w1, theta, w2, a, bounds, mode="trunc", v_reset=v_reset)


def _stateful(w1, theta, w2, a, bounds, mode, v_reset=0.0):
    T, B = a.shape[:2]
    sh = bounds.shifts()
    p1, n1 = split_signed(w1)
    ex, ih = Receptor(p1, sh["hid_exc"]), Receptor(n1, sh["hid_inh"])
    p2, n2 = split_signed(theta * w2)
    oe, oi = Receptor(p2, sh["out_exc"]), Receptor(n2, sh["out_inh"])
    thr, vr = s1615_units(theta), s1615_units(v_reset)
    v = np.full((B, w1.shape[0]), s1615_units(theta / 2.0), dtype=np.int64)
    v_out = np.zeros((B, w2.shape[0]), dtype=np.int64)
    spikes = np.zeros((T, B, w1.shape[0]), dtype=bool)
    vmin = vmax = int(v[0, 0])
    for t in range(T):
        v = v + ex.tick(a[t]) - ih.tick(a[t])
        if mode == "trunc":
            v = np.maximum(v, vr)
        s = v >= thr
        v = v - thr * s if mode == "soft" else np.where(s, vr, v)
        spikes[t] = s
        v_out = v_out + oe.tick(s) - oi.tick(s)        # spikes reach the output one tick later
        vmin, vmax = min(vmin, int(v.min())), max(vmax, int(v.max()))
    if max(abs(vmin), abs(vmax), int(np.abs(v_out).max())) > S1615_MAX_UNITS:
        raise OverflowError("s16.15 state overflow")
    sats = {"hid_exc": ex.saturations, "hid_inh": ih.saturations, "out_exc": oe.saturations,
            "out_inh": oi.saturations}
    return v_out * LSB / T, spikes, sats, sh


def host_readout(w2, theta, spikes):
    """Option C: hidden spikes from the chip, readout W2 on the host in float64."""
    return (theta * spikes.sum(axis=0)) @ w2.T / spikes.shape[0]
