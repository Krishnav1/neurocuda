"""NC-02A: map the Option-A1 network onto a *virtual* SpiNN-5 board with sPyNNaker 7.4.1.

Nothing runs on hardware: with [Machine] virtual_board = True sPyNNaker performs
partitioning, placement, routing and data generation as for a real 48-chip board,
then returns empty recordings. This checks that the construction is accepted by
the toolchain (cell parameters, delays 1..T, signed-weight receptor split,
max_expected_summed_weight) and reports the resources it would need.

Usage (from an empty working directory, with HOME pointing at a directory that
holds .spynnaker.cfg):
  python spinnaker_virtual_map.py INPUTS_NPZ SEED N_SAMPLES OUT_JSON [HIDDEN_PER_CORE TIME_SCALE_FACTOR]
"""
import json
import sys
import time

import numpy as np

import semantics as sm

T, P = 4, 16        # T* from C7; period P >= 3T separates samples (no state carries over)
TAU = CM = 2.0 ** -5  # tau_m == cm (power of two) -> R = 1; exp(-1/tau) underflows to 0


def conn_lists(w, delay):
    """FromListConnector lists (pre, post, |w|, delay) split by sign; w is (post, pre)."""
    post, pre = np.nonzero(w > 0)
    exc = [(int(i), int(j), float(w[j, i]), float(delay)) for j, i in zip(post, pre)]
    post, pre = np.nonzero(w < 0)
    inh = [(int(i), int(j), float(-w[j, i]), float(delay)) for j, i in zip(post, pre)]
    return exc, inh


def main(npz, seed, n, out_json, hidden_per_core=None, time_scale_factor=None):
    import spynnaker.pyNN as sim
    t0 = time.time()
    d = np.load(npz)
    w1, theta, w2 = d[f"w1_s{seed}"], float(d[f"theta_s{seed}"]), d[f"w2_s{seed}"]
    x = d["x_val"][d["nc02b_positions"][:n]]
    a = np.stack([np.floor((t + 1) * x + 0.5) - np.floor(t * x + 0.5) for t in range(T)])
    times = [[] for _ in range(784)]
    for b in range(n):
        for t in range(T):
            for j in np.flatnonzero(a[t, b]):
                times[j].append(float(1 + b * P + t))
    bounds = sm.worst_case_bounds(w1, theta, w2, T, unrolled=True)
    per_core = {"neurons_per_core": hidden_per_core} if hidden_per_core else {}

    sim.setup(timestep=1.0, time_scale_factor=time_scale_factor)
    inp = sim.Population(784, sim.SpikeSourceArray(spike_times=times), label="input")
    hid = sim.Population(100, sim.IF_curr_delta(tau_m=TAU, cm=CM, v_rest=theta / 2, v_reset=0.0, v_thresh=theta,
                                                tau_refrac=0.0, i_offset=0.0),
                         initial_values={"v": theta / 2}, label="hidden",
                         additional_parameters={"max_expected_summed_weight": [bounds.hid_exc, bounds.hid_inh],
                                                **per_core})
    out = sim.Population(10, sim.IF_curr_delta(tau_m=TAU, cm=CM, v_rest=0.0, v_reset=0.0, v_thresh=60000.0,
                                               tau_refrac=0.0, i_offset=0.0),
                         initial_values={"v": 0.0}, label="output",
                         additional_parameters={"max_expected_summed_weight": [bounds.out_exc, bounds.out_inh]})
    n_syn = 0
    for dl in range(1, T + 1):
        for pre, post, w in ((inp, hid, w1), (hid, out, theta * w2)):
            exc, inh = conn_lists(w, dl)
            sim.Projection(pre, post, sim.FromListConnector(exc), receptor_type="excitatory")
            sim.Projection(pre, post, sim.FromListConnector(inh), receptor_type="inhibitory")
            n_syn += len(exc) + len(inh)
    for dl in range(1, T):
        sim.Projection(hid, hid, sim.OneToOneConnector(), sim.StaticSynapse(weight=theta, delay=float(dl)),
                       receptor_type="inhibitory")
        n_syn += 100
    hid.record("spikes")
    out.record("v")
    run_ms = 1 + n * P + 2 * T
    sim.run(run_ms)
    from spynnaker.pyNN.data import SpynnakerDataView as View
    placements = list(View.iterate_placemements()) if hasattr(View, "iterate_placemements") else []
    cores = [(p.x, p.y, p.p, p.vertex.label) for p in placements]
    rep_dir = View.get_run_dir_path() if hasattr(View, "get_run_dir_path") else ""
    toolchain = {}
    for pop in (hid, out):
        v = pop._vertex  # sPyNNaker PopulationVertex (private API, read-only use)
        sh = v.get_ring_buffer_shifts()
        toolchain[pop.label] = {"ring_buffer_shifts": [int(i) for i in sh],
                                "weight_scales": [float(i) for i in v.get_weight_scales(sh)]}
    sim.end()
    res = {"hidden_neurons_per_core": hidden_per_core, "time_scale_factor": time_scale_factor,
           "seed": seed, "n_samples": n, "period_ms": P, "run_ms": run_ms, "synapses": n_syn,
           "shifts": bounds.shifts(), "toolchain_reported": toolchain, "n_cores_placed": len(cores),
           "chips_used": sorted({(x, y) for x, y, _, _ in cores}),
           "placements": cores, "report_dir": str(rep_dir), "runtime_s": time.time() - t0}
    with open(out_json, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "placements"}, indent=1))


if __name__ == "__main__":
    extra = [int(v) for v in sys.argv[5:7]]
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], *extra)
