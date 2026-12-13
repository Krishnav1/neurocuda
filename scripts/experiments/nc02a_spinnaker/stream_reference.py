"""NC-02A (R2/R3/R4): continuous tick-by-tick fixed-point reference for sPyNNaker 7.4.1.

This module simulates a whole sPyNNaker network specification (``NetSpec``) over
every timer tick of a run, not one sample at a time. It covers every input delay
copy, every recurrent delay, activity outside the intended windows, start-up and
drain ticks, and ring-buffer accounting. The NC-02B hardware jobs build their
PyNN network from the *same* ``NetSpec`` object, so the deployed network and
its reference cannot drift apart.

Rules replicated (sPyNNaker / spinn_common tag 7.4.1; file names under
neural_modelling/src/neuron unless stated):

* c_main.c timer_callback: ``time++`` (first tick is 0), then the ring-buffer slot
  ``time`` is moved into the neuron input buffers (neuron_transfer), then the neuron
  update runs with that input (background_callback -> neuron_do_timestep_update).
* neuron_impl_standard.h: per neuron, ``v`` and ``gsyn_exc``/``gsyn_inh`` are
  recorded *before* the state update, for the same tick ``time``. So the recorded
  v at tick n is the state left by tick n-1; gsyn at tick n is tick n's input.
* neuron_model_lif_impl.h (IF_curr_delta): if refract_timer <= 0:
  ``V = alpha - exp_TC*(alpha - V)``, ``alpha = I*R + V_rest``,
  ``I = exc*sf - inh*sf + I_offset``; else refract_timer--. Threshold ``V >= V_th``
  (threshold_type_static.h). On spike: ``V = V_reset``, refract_timer = T_refract.
  R = kdivk(tau_m, c_m); exp_TC = expk(-kdivk(ts, tau_m)); T_refract =
  lif_ceil_accum(kdivk(tau_refrac, ts)) (computed on chip at initialisation).
* input_type_delta.h: sf = kdivk(1.0, ts) multiplies the delta input.
* synapses.c process_fixed_synapses: a spike sent at tick n (its key carries the
  colour of tick n) adds its 16-bit weight word to slot n + delay; each addition
  saturates the uint16 slot at 0xFFFF; a synapse whose delay <= the colour delay
  (packet processed late) is skipped and counted.
* synapse_row.h: ring-buffer value -> input = value << shift (s16.15 units).
* spinn_common src/stdfix-exp.c expk: argument < -340695 (raw s16.15) returns 0.
* maths-util.h kdivk(a, b) = ((uint64) bits(a) << 15) / bits(b) (integer division).
* spinn_front_end_common DataType.S1615.encode_as_int:
  ``int(round(Decimal(str(value)) * 32768))`` (round half to even on the decimal text).
* synapse_io.py / synapse_dynamics_static.py: word = rint(|w| * 2**(15 - shift)) & 0xFFFF.
* population_vertex.py get_ring_buffer_shifts: shift = ceil(log2(max_summed)),
  +1 if 2**shift <= max_summed (max_summed from max_expected_summed_weight).
* spike_source_array_vertex.py: spike time t ms -> tick ceil(floor(1000 t) / ts_us).

Only the configuration used by the A1 construction is replicated exactly
(R = 1.0, sf = 1.0, exp_TC = 0 via the saturation branch of expk). Any other
configuration raises ``NotImplementedError`` instead of guessing a rounding rule.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Optional, Sequence

import numpy as np

LSB = 2.0 ** -15
ONE = 1 << 15                 # 1.0 in s16.15
U16 = 0xFFFF
INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1
EXPK_ZERO_BELOW = -340695     # spinn_common stdfix-exp.c: n < -340695 -> 0
RECEPTORS = ("excitatory", "inhibitory")


# ------------------------------------------------------------------ toolchain encodings
def s1615(value: float) -> int:
    """DataType.S1615.encode_as_int (spinn_front_end_common 7.4.1)."""
    v = float(value)
    if not (-65536.0 <= v <= 65535.999969482421875):
        raise ValueError(f"{v} out of s16.15 range")
    return int(round(Decimal(str(v)) * 32768))


def kdivk(a: int, b: int) -> int:
    """maths-util.h kdivk for non-negative raw s16.15 operands."""
    if a < 0 or b <= 0:
        raise NotImplementedError("kdivk replicated only for a >= 0, b > 0")
    return ((a << 15) // b) & 0xFFFFFFFF


def expk(n: int) -> int:
    """spinn_common expk on a raw s16.15 argument; only the saturation branches."""
    if n < EXPK_ZERO_BELOW:
        return 0
    if n > 363408:
        return INT32_MAX
    raise NotImplementedError("table-based expk branch is not replicated")


def lif_ceil_accum(bits: int) -> int:
    integer, fraction = bits >> 15, bits & 0x7FFF
    return integer + 1 if fraction > 0 else integer


def ring_buffer_shift(max_summed_weight: float) -> int:
    w = float(max_summed_weight)
    p = 0 if w <= 0 else int(math.ceil(max(0.0, math.log2(w))))
    if 2 ** p <= w:
        p += 1
    return p


def weight_words(magnitudes, shift: int) -> np.ndarray:
    """16-bit words; raises where the toolchain would silently wrap with & 0xFFFF."""
    m = np.asarray(magnitudes, dtype=np.float64)
    if (m < 0).any():
        raise ValueError("magnitudes must be >= 0 (sign is the receptor)")
    q = np.rint(m * 2.0 ** (15 - shift)).astype(np.int64)
    if q.size and q.max() > U16:
        raise OverflowError(f"weight word {q.max()} > 65535 at shift {shift}")
    return q


# ------------------------------------------------------------------ network specification
@dataclass
class Cell:
    """IF_curr_delta parameters in PyNN units (ms, nF, mV, nA)."""
    tau_m: float
    cm: float
    v_rest: float
    v_reset: float
    v_thresh: float
    tau_refrac: float = 0.0
    i_offset: float = 0.0
    v_init: Optional[float] = None


@dataclass
class Population:
    name: str
    n: int
    cell: Cell
    max_summed: Sequence[float]             # max_expected_summed_weight [exc, inh]
    neurons_per_core: Optional[int] = None
    record: Sequence[str] = ("spikes", "v", "gsyn_exc", "gsyn_inh")
    hw_params: Dict = field(default_factory=dict)   # toolchain-only settings; no effect on arithmetic


@dataclass
class Source:
    name: str
    n: int
    spike_ticks: List[List[int]]
    record: Sequence[str] = ()


@dataclass
class Projection:
    """FromList-style projection: rows (pre, post, |w|, delay_ticks), one receptor."""
    pre: str
    post: str
    receptor: str
    conns: np.ndarray                         # (k, 4) float: pre, post, |w|, delay
    label: str = ""

    def __post_init__(self):
        self.conns = np.asarray(self.conns, dtype=np.float64).reshape(-1, 4)
        if self.receptor not in RECEPTORS:
            raise ValueError(self.receptor)
        if (self.conns[:, 2] < 0).any():
            raise ValueError("weights are magnitudes; use the inhibitory receptor for negative weights")
        d = self.conns[:, 3]
        if (d != np.round(d)).any() or (d < 1).any():
            raise ValueError("delays must be whole ticks >= 1")


@dataclass
class NetSpec:
    run_ticks: int
    populations: List[Population]
    sources: List[Source]
    projections: List[Projection]
    timestep_ms: float = 1.0
    time_scale_factor: Optional[int] = None
    meta: Dict = field(default_factory=dict)

    def pop(self, name):
        for p in self.populations:
            if p.name == name:
                return p
        raise KeyError(name)

    def size(self, name):
        for s in self.sources:
            if s.name == name:
                return s.n
        return self.pop(name).n

    def shifts(self, name):
        return [ring_buffer_shift(w) for w in self.pop(name).max_summed]


def encoded_cell(cell: Cell, timestep_ms: float = 1.0) -> Dict[str, int]:
    """Raw s16.15 parameters and the values the chip derives from them at start-up."""
    ts = s1615(timestep_ms)
    tau, cm = s1615(cell.tau_m), s1615(cell.cm)
    enc = {
        "ts": ts, "tau_m": tau, "cm": cm,
        "v_rest": s1615(cell.v_rest), "v_reset": s1615(cell.v_reset),
        "v_thresh": s1615(cell.v_thresh), "i_offset": s1615(cell.i_offset),
        "tau_refrac": s1615(cell.tau_refrac),
        "v_init": s1615(cell.v_rest if cell.v_init is None else cell.v_init),
    }
    enc["R"] = kdivk(tau, cm)
    enc["exp_TC"] = expk(-kdivk(ts, tau))
    enc["T_refract"] = lif_ceil_accum(kdivk(enc["tau_refrac"], ts))
    enc["scale_factor"] = kdivk(ONE, ts)
    return enc


def _require_replicated(enc, name):
    if enc["R"] != ONE or enc["scale_factor"] != ONE or enc["exp_TC"] != 0:
        raise NotImplementedError(
            f"{name}: only R = 1.0, delta scale 1.0 and exp_TC = 0 are replicated bit-exactly "
            f"(got R={enc['R']}, sf={enc['scale_factor']}, exp_TC={enc['exp_TC']})")


# ------------------------------------------------------------------ simulation
@dataclass
class Result:
    spikes: Dict[str, np.ndarray]             # (ticks, n) bool, recorded at the tick they occur
    v: Dict[str, np.ndarray]                  # (ticks, n) int64 raw s16.15, recorded before update
    gsyn_exc: Dict[str, np.ndarray]           # (ticks, n) int64 raw, this tick's input
    gsyn_inh: Dict[str, np.ndarray]
    saturated_slots: Dict[str, int]           # receptor slots whose total exceeded 0xFFFF
    words: Dict[str, np.ndarray]              # (ticks, n_cores) synaptic words processed per post core
    rows: Dict[str, np.ndarray]               # (ticks, n_cores) rows (one per spike, projection, core)
    packets: Dict[str, np.ndarray]            # (ticks,) spikes sent by each population / source
    shifts: Dict[str, List[int]]
    encoded: Dict[str, Dict[str, int]]


def _cores(pop: Population) -> np.ndarray:
    npc = pop.neurons_per_core or pop.n
    return np.arange(pop.n) // npc


def simulate(spec: NetSpec, colour_delay: int = 0) -> Result:
    """Run the whole specification tick by tick. ``colour_delay`` > 0 models packets
    processed that many ticks late on every core (synapses with delay <= it are skipped)."""
    n_ticks = spec.run_ticks
    max_delay = int(max([p.conns[:, 3].max() for p in spec.projections if len(p.conns)] + [1]))
    names = [p.name for p in spec.populations]
    enc = {p.name: encoded_cell(p.cell, spec.timestep_ms) for p in spec.populations}
    for p in spec.populations:
        _require_replicated(enc[p.name], p.name)
    shifts = {p.name: spec.shifts(p.name) for p in spec.populations}

    # synaptic matrices: per projection, per delay, dense (n_pre, n_post) words; row lengths
    mats = []
    for pr in spec.projections:
        post = spec.pop(pr.post)
        r = RECEPTORS.index(pr.receptor)
        words = weight_words(pr.conns[:, 2], shifts[pr.post][r])
        pre_i = pr.conns[:, 0].astype(np.int64)
        post_i = pr.conns[:, 1].astype(np.int64)
        dl = pr.conns[:, 3].astype(np.int64)
        by_delay = {}
        for d in np.unique(dl):
            m = np.zeros((spec.size(pr.pre), post.n), dtype=np.int64)
            sel = dl == d
            np.add.at(m, (pre_i[sel], post_i[sel]), words[sel])
            by_delay[int(d)] = m
        cores = _cores(post)
        n_cores = int(cores.max()) + 1
        row_len = np.zeros((spec.size(pr.pre), n_cores), dtype=np.int64)  # words per (pre, core)
        np.add.at(row_len, (pre_i, cores[post_i]), 1)
        skip = np.zeros((spec.size(pr.pre), n_cores), dtype=np.int64)
        if colour_delay:
            np.add.at(skip, (pre_i[dl <= colour_delay], cores[post_i[dl <= colour_delay]]), 1)
        mats.append((pr, r, by_delay, row_len, skip))

    rb = {nm: np.zeros((2, n_ticks + max_delay + 2, spec.pop(nm).n), dtype=np.int64) for nm in names}
    V = {nm: np.full(spec.pop(nm).n, enc[nm]["v_init"], dtype=np.int64) for nm in names}
    refr = {nm: np.zeros(spec.pop(nm).n, dtype=np.int64) for nm in names}
    rec_shape = {nm: (n_ticks, spec.pop(nm).n) for nm in names}
    spikes = {nm: np.zeros(rec_shape[nm], dtype=bool) for nm in names}
    v_rec = {nm: np.zeros(rec_shape[nm], dtype=np.int64) for nm in names}
    ge = {nm: np.zeros(rec_shape[nm], dtype=np.int64) for nm in names}
    gi = {nm: np.zeros(rec_shape[nm], dtype=np.int64) for nm in names}
    n_cores = {nm: int(_cores(spec.pop(nm)).max()) + 1 for nm in names}
    words_t = {nm: np.zeros((n_ticks, n_cores[nm]), dtype=np.int64) for nm in names}
    rows_t = {nm: np.zeros((n_ticks, n_cores[nm]), dtype=np.int64) for nm in names}
    skipped = {nm: 0 for nm in names}
    packets = {s.name: np.zeros(n_ticks, dtype=np.int64) for s in spec.sources}
    packets.update({nm: np.zeros(n_ticks, dtype=np.int64) for nm in names})

    src_spk = {}
    for s in spec.sources:
        m = np.zeros((n_ticks, s.n), dtype=bool)
        for i, ticks in enumerate(s.spike_ticks):
            for t in ticks:
                if not (0 <= int(t) < n_ticks):
                    raise ValueError(f"source {s.name}[{i}] spike tick {t} outside the run")
                m[int(t), i] = True
        src_spk[s.name] = m

    for n in range(n_ticks):
        fired = {}
        for nm in names:
            e = enc[nm]
            exc_w = np.minimum(rb[nm][0, n], U16) << shifts[nm][0]
            inh_w = np.minimum(rb[nm][1, n], U16) << shifts[nm][1]
            v_rec[nm][n] = V[nm]
            ge[nm][n], gi[nm][n] = exc_w, inh_w
            active = refr[nm] <= 0
            alpha = exc_w - inh_w + e["i_offset"] + e["v_rest"]          # I * R(=1) + V_rest
            if (alpha > INT32_MAX).any() or (alpha < INT32_MIN).any():
                raise OverflowError(f"{nm}: s16.15 overflow at tick {n}")
            V[nm] = np.where(active, alpha, V[nm])                        # exp_TC == 0
            refr[nm] = np.where(active, refr[nm], refr[nm] - 1)
            s = V[nm] >= e["v_thresh"]
            V[nm] = np.where(s, e["v_reset"], V[nm])
            refr[nm] = np.where(s, e["T_refract"], refr[nm])
            spikes[nm][n] = s
            fired[nm] = s
            packets[nm][n] = int(s.sum())
        for sname, m in src_spk.items():
            fired[sname] = m[n]
            packets[sname][n] = int(m[n].sum())
        for pr, r, by_delay, row_len, skip in mats:
            idx = np.flatnonzero(fired[pr.pre])
            if idx.size == 0:
                continue
            rl = row_len[idx]
            words_t[pr.post][n] += rl.sum(axis=0)
            rows_t[pr.post][n] += (rl > 0).sum(axis=0)
            skipped[pr.post] += int(skip[idx].sum())
            for d, m in by_delay.items():
                if d <= colour_delay:
                    continue
                rb[pr.post][r, n + d] += m[idx].sum(axis=0)

    sat = {}
    for nm in names:
        for r, rn in enumerate(RECEPTORS):
            sat[f"{nm}.{rn}"] = int((rb[nm][r, :n_ticks] > U16).sum())
        sat[f"{nm}.skipped_synapses"] = skipped[nm]
    return Result(spikes, v_rec, ge, gi, sat, words_t, rows_t, packets, shifts, enc)


# ------------------------------------------------------------------ the A1 construction
TAU_A1 = CM_A1 = 2.0 ** -5
V_THRESH_OUT = 60000.0
MAX_ROW_SYNAPSES = 256       # master population table limit for static synapses (7.4.1)


def split_signed(w):
    return np.clip(w, 0, None), np.clip(-w, 0, None)


def worst_case_max_summed(w1, theta, w2, T):
    """max_expected_summed_weight per receptor that no binary input in one T-window can
    exceed (input copies of T steps, T-1 self-inhibition copies, T hidden steps)."""
    p1, n1 = split_signed(w1)
    p2, n2 = split_signed(theta * w2)
    return ([T * p1.sum(axis=1).max(), T * n1.sum(axis=1).max() + (T - 1) * theta],
            [T * p2.sum(axis=1).max(), T * n2.sum(axis=1).max()])


def dense_to_conns(w, delays):
    """Signed dense (post, pre) matrix -> (exc, inh) FromList rows over the given delays."""
    out = []
    for sign in (1, -1):
        post, pre = np.nonzero(sign * w > 0)
        mag = np.abs(w[post, pre])
        rows = [np.column_stack([pre, post, mag, np.full(pre.size, d)]) for d in delays]
        out.append(np.vstack(rows) if rows else np.zeros((0, 4)))
    return out


@dataclass
class A1Layout:
    T: int
    P: int
    S0: int
    B: int

    def start(self, b):
        return self.S0 + b * self.P

    def window_ticks(self, b):        # hidden evaluation tick of step tau is start + tau + 1
        return [self.start(b) + tau + 1 for tau in range(self.T)]

    def gsyn_readout_tick(self, b):   # output input (gsyn) recorded at the output's update tick
        return self.start(b) + self.T + 1

    def v_readout_tick(self, b):      # recorded v shows that update one tick later
        return self.start(b) + self.T + 2


def min_safe_period(T):
    """Conservative bound proved in STREAM_ANALYSIS.md: P >= 3T - 2."""
    return 3 * T - 2


def a1_spec(w1, theta, w2, trains, T=4, P=16, S0=1, hidden_per_core=None, time_scale_factor=None,
            max_summed=None, run_ticks=None, allow_unsafe_period=False):
    """NetSpec of the A1 delay-line network for binary trains (T, B, n_in)."""
    trains = np.asarray(trains)
    if trains.shape[0] != T or not np.isin(trains, (0, 1)).all():
        raise ValueError("trains must be binary with shape (T, B, n_in)")
    if P < min_safe_period(T) and not allow_unsafe_period:
        raise ValueError(f"P={P} < 3T-2={min_safe_period(T)}: samples could interact")
    _, B, n_in = trains.shape
    n_hid, n_out = w1.shape[0], w2.shape[0]
    lay = A1Layout(T, P, S0, B)
    ticks = [[] for _ in range(n_in)]
    for b in range(B):
        for t in range(T):
            for j in np.flatnonzero(trains[t, b]):
                ticks[j].append(lay.start(b) + t)
    hid_ms, out_ms = max_summed or worst_case_max_summed(w1, theta, w2, T)
    last = lay.start(B - 1)
    need = last + 3 * T + 1            # last residual output input at last+3T-1, its v at +1
    run = run_ticks or max(need, S0 + B * P)
    if run < need:
        raise ValueError(f"run_ticks {run} < {need}: drain ticks would be cut off")
    hw = {"incoming_spike_buffer_size": 1024, "drop_late_spikes": False}
    hid_cell = Cell(TAU_A1, CM_A1, v_rest=theta / 2.0, v_reset=0.0, v_thresh=theta, v_init=theta / 2.0)
    out_cell = Cell(TAU_A1, CM_A1, v_rest=0.0, v_reset=0.0, v_thresh=V_THRESH_OUT, v_init=0.0)
    # sPyNNaker 7.4.1 sizes a FromList row by the whole target population (it ignores
    # neurons_per_core) and allows at most 256 synapses per row, so delays are grouped
    # per projection such that (delays in the group) x (target size) <= 256.
    projs = []
    for pre, post, w, n_post in (("input", "hidden", w1, n_hid), ("hidden", "output", theta * w2, n_out)):
        group = max(1, MAX_ROW_SYNAPSES // n_post)
        for g0 in range(1, T + 1, group):
            ds = list(range(g0, min(T, g0 + group - 1) + 1))
            tag = f"d{ds[0]}-{ds[-1]}"
            exc, inh = dense_to_conns(w, ds)
            short = "in_hid" if pre == "input" else "hid_out"
            projs.append(Projection(pre, post, "excitatory", exc, f"{short}_exc_{tag}"))
            projs.append(Projection(pre, post, "inhibitory", inh, f"{short}_inh_{tag}"))
    self_inh = np.vstack([np.column_stack([np.arange(n_hid), np.arange(n_hid), np.full(n_hid, theta),
                                           np.full(n_hid, d)]) for d in range(1, T)]) if T > 1 \
        else np.zeros((0, 4))
    projs.append(Projection("hidden", "hidden", "inhibitory", self_inh, "hid_self_inh"))
    spec = NetSpec(
        run_ticks=run,
        populations=[Population("hidden", n_hid, hid_cell, hid_ms, hidden_per_core, hw_params=dict(hw)),
                     Population("output", n_out, out_cell, out_ms, hw_params=dict(hw))],
        sources=[Source("input", n_in, ticks)],
        projections=projs,
        time_scale_factor=time_scale_factor,
        meta={"construction": "A1", "T": T, "P": P, "S0": S0, "B": B, "theta": float(theta)})
    return spec, lay


def a1_readout(res: Result, lay: A1Layout):
    """Per-sample decoding of a stream result with the frozen timing convention."""
    B, T = lay.B, lay.T
    hs = res.spikes["hidden"]
    win = np.stack([hs[lay.window_ticks(b)] for b in range(B)], axis=1)          # (T, B, n_hid)
    v_out = np.stack([res.v["output"][lay.v_readout_tick(b)] for b in range(B)])  # raw, sum over T
    g_out = np.stack([res.gsyn_exc["output"][lay.gsyn_readout_tick(b)]
                      - res.gsyn_inh["output"][lay.gsyn_readout_tick(b)] for b in range(B)])
    in_window = np.zeros(hs.shape[0], dtype=bool)
    for b in range(B):
        in_window[lay.window_ticks(b)] = True
    residual = hs & ~in_window[:, None]
    return {"window_spikes": win, "v_out_raw": v_out, "gsyn_out_raw": g_out,
            "y": v_out * LSB / T, "pred": v_out.argmax(axis=1),
            "residual_hidden_spikes": int(residual.sum()),
            "window_hidden_spikes": int(win.sum()),
            "output_spikes": int(res.spikes["output"].sum()),
            "residual_mask": residual}
