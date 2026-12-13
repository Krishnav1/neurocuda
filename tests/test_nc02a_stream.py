"""NC-02A R2-R4: tests for the continuous tick-by-tick sPyNNaker reference (numpy only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "nc02a_spinnaker"))

import semantics as sm  # noqa: E402
import stream_reference as sr  # noqa: E402

LSB = sr.LSB


def test_toolchain_encodings_for_a1_cell():
    enc = sr.encoded_cell(sr.Cell(2 ** -5, 2 ** -5, v_rest=1.5, v_reset=0.0, v_thresh=3.0))
    assert enc["tau_m"] == enc["cm"] == 1024
    assert enc["R"] == 1 << 15                 # kdivk(tau, cm) == 1.0 exactly
    assert enc["exp_TC"] == 0                  # expk(-32): saturation branch returns 0
    assert enc["T_refract"] == 0
    assert enc["scale_factor"] == 1 << 15      # delta input scale 1/ts == 1.0


def test_s1615_rounds_half_even_on_decimal_text():
    assert sr.s1615(0.5 * LSB) == 0
    assert sr.s1615(1.5 * LSB) == 2
    assert sr.s1615(-3.25) == -3.25 * 32768
    with pytest.raises(ValueError):
        sr.s1615(70000.0)


def test_shift_rule_and_word_overflow():
    assert sr.ring_buffer_shift(1.0) == 1      # 2**0 <= 1 -> +1
    assert sr.ring_buffer_shift(1.01) == 1
    assert sr.ring_buffer_shift(300.0) == 9
    assert sr.ring_buffer_shift(0.0) == 0
    assert list(sr.weight_words([1.0, 0.25], 1)) == [16384, 4096]
    assert list(sr.weight_words([3.0], 1)) == [49152]
    with pytest.raises(OverflowError):
        sr.weight_words([4.0], 1)              # 65536 does not fit; the toolchain would wrap to 0


def test_unreplicated_configuration_is_refused():
    with pytest.raises(NotImplementedError):
        sr.simulate(_one_cell_spec(tau_m=10.0, cm=1.0))


def _one_cell_spec(tau_m=2 ** -5, cm=2 ** -5, ticks=12, spikes=((3,), (3, 6)), weights=(0.5, 0.75),
                   delay=1, v_thresh=1000.0, max_summed=(4.0, 4.0), tau_refrac=0.0):
    cell = sr.Cell(tau_m, cm, v_rest=1.25, v_reset=-2.0, v_thresh=v_thresh, tau_refrac=tau_refrac)
    src = sr.Source("in", 2, [list(s) for s in spikes])
    projs = [sr.Projection("in", "n", "excitatory", [[0, 0, weights[0], delay]]),
             sr.Projection("in", "n", "inhibitory", [[1, 0, weights[1], delay]])]
    return sr.NetSpec(ticks, [sr.Population("n", 1, cell, max_summed)], [src], projs)


def test_recording_convention_v_before_update_gsyn_same_tick():
    res = sr.simulate(_one_cell_spec())
    v = res.v["n"][:, 0] * LSB
    ge = res.gsyn_exc["n"][:, 0] * LSB
    gi = res.gsyn_inh["n"][:, 0] * LSB
    # spikes at tick 3 (both) and 6 (inhibitory), delay 1 -> input applied at ticks 4 and 7
    assert ge[4] == 0.5 and gi[4] == 0.75 and gi[7] == 0.75 and ge[7] == 0
    assert v[0] == 1.25                         # v_init
    assert v[5] == 1.25 + 0.5 - 0.75            # recorded one tick after the update at tick 4
    assert v[8] == 1.25 - 0.75
    assert v[6] == 1.25 and v[9] == 1.25        # memoryless: back to V_rest


@pytest.mark.parametrize("d", [1, 2, 3, 4, 7])
def test_delay_alignment(d):
    res = sr.simulate(_one_cell_spec(delay=d, ticks=20))
    hits = np.flatnonzero(res.gsyn_exc["n"][:, 0])
    assert list(hits) == [3 + d]


def test_hard_reset_and_zero_refractory_allow_consecutive_spikes():
    spec = _one_cell_spec(spikes=((2, 3, 4), ()), weights=(1.0, 0.0), v_thresh=2.0)
    res = sr.simulate(spec)
    s = res.spikes["n"][:, 0]
    assert list(np.flatnonzero(s)) == [3, 4, 5]
    assert res.v["n"][4, 0] * LSB == -2.0      # recorded value after a spike is V_reset


def test_refractory_countdown():
    spec = _one_cell_spec(spikes=((2, 3, 4, 5), ()), weights=(1.0, 0.0), v_thresh=2.0, tau_refrac=2.0)
    s = sr.simulate(spec).spikes["n"][:, 0]
    assert list(np.flatnonzero(s)) == [3, 6]    # T_refract = 2 ticks skipped after each spike


def test_saturation_is_flagged_and_clamped():
    w = 65535 * 2 ** -15                       # one full-scale word at shift 0
    spec = _one_cell_spec(spikes=((3,), ()), weights=(w, 0.0), max_summed=(0.9, 0.9))
    spec.sources[0] = sr.Source("in", 3, [[3], [], [3]])
    spec.projections.append(sr.Projection("in", "n", "excitatory", [[2, 0, w, 1]]))
    res = sr.simulate(spec)
    assert res.saturated_slots["n.excitatory"] == 1
    assert res.gsyn_exc["n"][4, 0] == 0xFFFF


def test_late_packets_skip_short_delays():
    res = sr.simulate(_one_cell_spec(delay=1), colour_delay=1)
    assert res.saturated_slots["n.skipped_synapses"] == 3   # 3 delay-1 events, all late
    assert not res.gsyn_exc["n"].any()


@pytest.mark.parametrize("T", [1, 2, 4])
def test_stream_matches_isolated_emulator(T):
    rng = np.random.default_rng(T)
    w1 = rng.normal(0, 1.2, (6, 9))
    w2 = rng.normal(0, 1.0, (3, 6))
    theta = 1.3
    a = (rng.random((T, 7, 9)) < 0.6).astype(float)
    spec, lay = sr.a1_spec(w1, theta, w2, a, T=T, P=4 * T)
    ro = sr.a1_readout(sr.simulate(spec), lay)
    out, spk, sats, _ = sm.unrolled_exact(w1, theta, w2, a, sm.worst_case_bounds(w1, theta, w2, T, True))
    assert np.array_equal(ro["window_spikes"], spk)
    assert np.array_equal(ro["y"], out)
    assert np.array_equal(ro["v_out_raw"], ro["gsyn_out_raw"])


def _witness(P, T=4):
    w1 = np.array([[10.0, 0.6]])
    w2 = np.array([[1.0]])
    a = np.zeros((T, 2, 2))
    a[T - 1, 0, 0] = 1.0
    a[0, 1, 1] = 1.0
    spec, lay = sr.a1_spec(w1, 1.0, w2, a, T=T, P=P, allow_unsafe_period=True)
    ro = sr.a1_readout(sr.simulate(spec), lay)
    _, spk, _, _ = sm.unrolled_exact(w1, 1.0, w2, a, sm.worst_case_bounds(w1, 1.0, w2, T, True))
    return int((ro["window_spikes"] != spk).sum()), ro


def test_spacing_bound_is_tight():
    assert sr.min_safe_period(4) == 10
    assert _witness(9)[0] > 0                  # 3T - 3: stale inhibition reaches the next window
    assert _witness(10)[0] == 0
    assert _witness(16)[0] == 0
    assert _witness(16)[1]["residual_hidden_spikes"] > 0   # residual activity exists but is harmless


def test_a1_spec_guards():
    w1, w2 = np.ones((2, 3)), np.ones((1, 2))
    with pytest.raises(ValueError):
        sr.a1_spec(w1, 1.0, w2, np.zeros((4, 1, 3)), P=9)
    with pytest.raises(ValueError):
        sr.a1_spec(w1, 1.0, w2, np.full((4, 1, 3), 0.5))
    with pytest.raises(ValueError):
        sr.Projection("a", "b", "excitatory", [[0, 0, -1.0, 1]])
    with pytest.raises(ValueError):
        sr.Projection("a", "b", "excitatory", [[0, 0, 1.0, 1.5]])


def test_rows_respect_256_synapse_limit():
    w1 = np.ones((100, 5))
    w2 = np.ones((10, 100))
    spec, _ = sr.a1_spec(w1, 1.0, w2, np.zeros((4, 1, 5)))
    for p in spec.projections:
        if not len(p.conns):
            continue
        per_pre = np.bincount(p.conns[:, 0].astype(int))
        assert per_pre.max() <= sr.MAX_ROW_SYNAPSES, p.label


def test_exact_tie_fires():
    """threshold_type_static.h: V >= V_thresh; V_rest 1.25 + 0.75 == 2.0 exactly."""
    spec = _one_cell_spec(spikes=((3,), ()), weights=(0.75, 0.0), v_thresh=2.0)
    s = sr.simulate(spec).spikes["n"][:, 0]
    assert list(np.flatnonzero(s)) == [4]
