"""NC-02A: the sPyNNaker-arithmetic emulator and the finite-horizon (delay-line) construction.

Portable: numpy only (no NEST, no sPyNNaker). Weights are drawn on the s16.15 /
weight-word grid so that quantization is lossless; any difference from the C7
semantics would then be a construction error, not rounding.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "nc02a_spinnaker"))
import semantics as sm  # noqa: E402


@pytest.mark.parametrize("w,shift", [(0.5, 0), (0.9, 0), (1.0, 1), (1.5, 1), (2.0, 2), (3.0, 2), (4.0, 3), (300.0, 9)])
def test_ring_buffer_shift_matches_spynnaker_rule(w, shift):
    assert sm.ring_buffer_shift(w) == shift


def test_quantize_refuses_to_wrap():
    with pytest.raises(OverflowError):
        sm.quantize(np.array([2.5]), 0)          # 2.5 * 2**15 > 65535 would wrap with & 0xFFFF
    assert sm.quantize(np.array([1.0]), 1)[0] == 2 ** 14


def _grid_net(rng, n_in, h, o, shift):
    step = 2.0 ** (shift - 15)
    w1 = rng.integers(-40, 41, (h, n_in)) * step * 8
    w2 = rng.integers(-40, 41, (o, h)) * step * 8
    theta = 64 * step * 8
    return w1, theta, w2


@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_unrolled_builtin_construction_is_exact_on_grid(T):
    rng = np.random.default_rng(T)
    w1, theta, w2 = _grid_net(rng, 30, 12, 4, shift=6)
    a = (rng.random((T, 200, 30)) < 0.4).astype(float)
    b = sm.Bounds(64.0, 64.0, 64.0, 64.0)          # shift 7 everywhere; weights lie on that grid
    assert max(vars(sm.worst_case_bounds(w1, theta, w2, T, True)).values()) < 64.0
    ref_out, ref_sp = sm.c7_float(w1, theta, w2, a)
    out, sp, sats, _ = sm.unrolled_exact(w1, theta, w2, a, b)
    assert sum(sats.values()) == 0
    assert (sp == ref_sp).all()
    assert np.abs(out - ref_out).max() == 0.0


def test_custom_soft_reset_is_exact_on_grid():
    rng = np.random.default_rng(1)
    w1, theta, w2 = _grid_net(rng, 30, 12, 4, shift=6)
    a = (rng.random((4, 200, 30)) < 0.4).astype(float)
    ref_out, ref_sp = sm.c7_float(w1, theta, w2, a)
    out, sp, sats, _ = sm.native_soft_reset(w1, theta, w2, a, sm.Bounds(64.0, 64.0, 64.0, 64.0))
    assert sum(sats.values()) == 0 and (sp == ref_sp).all() and np.abs(out - ref_out).max() == 0.0


def test_if_trunc_emulator_matches_float_hard_reset_model_on_grid():
    rng = np.random.default_rng(2)
    w1, theta, w2 = _grid_net(rng, 30, 12, 4, shift=6)
    a = (rng.random((4, 200, 30)) < 0.4).astype(float)
    f_out, f_sp = sm.hard_reset_float(w1, theta, w2, a, v_reset=0.0, floor=True)
    out, sp, _, _ = sm.trunc_hard_reset(w1, theta, w2, a, sm.Bounds(64.0, 64.0, 64.0, 64.0))
    assert (sp == f_sp).all() and np.abs(out - f_out).max() == 0.0
    # and the hard reset really differs from C7 somewhere (negative control)
    _, c7_sp = sm.c7_float(w1, theta, w2, a)
    assert (sp != c7_sp).any()


def test_saturation_is_counted_and_clamped():
    r = sm.Receptor(np.full((1, 3), 1.0), shift=1)    # word = 2**14 each; three spikes = 49152 < 65535
    assert r.tick(np.ones((1, 3)))[0, 0] == 49152 << 1 and r.saturations == 0
    r = sm.Receptor(np.full((1, 5), 1.0), shift=1)    # five spikes = 81920 -> clamps at 65535
    assert r.tick(np.ones((1, 5)))[0, 0] == 0xFFFF << 1 and r.saturations == 1


def test_host_readout_equals_c7_output_for_identical_spikes():
    rng = np.random.default_rng(3)
    w1, w2, theta = rng.normal(size=(8, 20)), rng.normal(size=(3, 8)), 1.3
    a = (rng.random((4, 50, 20)) < 0.5).astype(float)
    ref_out, ref_sp = sm.c7_float(w1, theta, w2, a)
    assert np.allclose(sm.host_readout(w2, theta, ref_sp), ref_out, rtol=0, atol=1e-12)
