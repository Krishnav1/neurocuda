"""
Independent NumPy reference for feed-forward IF networks (no torch import).

Used to cross-check the PyTorch execution path (``neurocuda.temporal.run_snn``)
spike for spike, and later as the yardstick for hardware runs.

Network: ``x -> W_1 -> IF_1 -> W_2 -> IF_2 -> ... -> W_L -> (decoded output)``
with fully connected layers ``W_l`` of shape (out, in), optional biases ``b_l``,
IF thresholds ``theta_l`` (scalar or one per neuron) for every hidden layer, and
a final non-spiking layer.

Mathematics, per timestep t = 0 .. T-1 (identical to neurocuda.temporal docs):

    input   a_0(t) = x                                     (analog), or
            a_0(t) = floor((t+1) p + 1/2) - floor(t p + 1/2)  (rate, p = x in [0, 1])
    layer   I_l(t) = W_l a_{l-1}(t) + b_l
    IF      v_l <- v_l + I_l(t);  s_l(t) = [v_l >= theta_l];  v_l <- v_l - theta_l s_l(t)
            a_l(t) = theta_l s_l(t)                        (graded spike)
            v_l before step 0 = theta_l / 2
    output  y = (1/T) sum_t (W_L a_{L-1}(t) + b_L)

Precision: all arithmetic is done in ``dtype`` (default float64). For a
spike-exact comparison run the PyTorch model in the same dtype.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def rate_spikes(p: np.ndarray, t: int) -> np.ndarray:
    """Deterministic rate code for step t; p must already lie in [0, 1]."""
    p = np.asarray(p, dtype=np.float64)
    if p.size and (p.min() < 0.0 or p.max() > 1.0):
        raise ValueError("rate encoding needs intensities in [0, 1]")
    return np.floor((t + 1) * p + 0.5) - np.floor(t * p + 0.5)


def simulate_if_network(weights: Sequence[np.ndarray], thresholds: Sequence, x: np.ndarray, T: int,
                        encoding: str = "analog", biases: Optional[Sequence[Optional[np.ndarray]]] = None,
                        dtype=np.float64):
    """Simulate a feed-forward IF network.

    Args:
        weights: [W_1, ..., W_L], W_l of shape (out_l, in_l).
        thresholds: [theta_1, ..., theta_{L-1}], scalar or shape (out_l,).
        x: input batch, shape (B, in_1).
        T: timesteps (>= 1).
        encoding: "analog" or "rate".
        biases: optional [b_1, ..., b_L] (entries may be None).

    Returns:
        dict with "output" (B, out_L), "spikes" [(T, B, out_l) bool per hidden layer],
        "spike_counts" [(B, out_l) per hidden layer], "inputs" (T, B, in_1).
    """
    if len(thresholds) != len(weights) - 1:
        raise ValueError("need one threshold entry per hidden layer (len(weights) - 1)")
    if encoding not in ("analog", "rate"):
        raise ValueError("encoding must be 'analog' or 'rate'")
    if int(T) != T or T < 1:
        raise ValueError("T must be a positive integer")
    W = [np.asarray(w, dtype=dtype) for w in weights]
    b = [None if (biases is None or biases[i] is None) else np.asarray(biases[i], dtype=dtype)
         for i in range(len(W))]
    theta = [np.asarray(th, dtype=dtype) for th in thresholds]
    x = np.asarray(x, dtype=dtype)
    B = x.shape[0]

    v = [np.broadcast_to(theta[l] / 2, (B, W[l].shape[0])).astype(dtype).copy() for l in range(len(theta))]
    spikes: List[list] = [[] for _ in theta]
    inputs = []
    out_sum = np.zeros((B, W[-1].shape[0]), dtype=dtype)

    for t in range(T):
        a = x if encoding == "analog" else rate_spikes(x, t).astype(dtype)
        inputs.append(a)
        for l in range(len(theta)):
            current = a @ W[l].T
            if b[l] is not None:
                current = current + b[l]
            v[l] = v[l] + current
            s = v[l] >= theta[l]
            v[l] = v[l] - theta[l] * s
            spikes[l].append(s)
            a = theta[l] * s.astype(dtype)
        y = a @ W[-1].T
        if b[-1] is not None:
            y = y + b[-1]
        out_sum = out_sum + y

    traces = [np.stack(s) for s in spikes]
    return {
        "output": out_sum / T,
        "spikes": traces,
        "spike_counts": [tr.sum(axis=0) for tr in traces],
        "inputs": np.stack(inputs),
    }
