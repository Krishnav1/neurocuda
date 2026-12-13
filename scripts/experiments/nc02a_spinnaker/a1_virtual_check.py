"""NC-02A R4: run the exact A1 NetSpec through sPyNNaker 7.4.1 on a *virtual* board.

Nothing runs on hardware. With [Machine] virtual_board = True sPyNNaker partitions,
places, routes and generates every core's data, then stops. This script reads that
generated data back and checks it against the continuous reference:
ring-buffer shifts, spike-buffer size, late-spike flag, raw neuron parameters,
every 16-bit synaptic word (multiset per core), and the S16.15 encoder itself.
It also records placements (application vs system cores), SDRAM and routing.

Usage (empty working dir; HOME holds .spynnaker.cfg with virtual_board = True):
  python a1_virtual_check.py INPUTS_NPZ SEED OUT_JSON [HIDDEN_PER_CORE TSF]
"""
from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np

import spinnaker_build as sb
import stream_reference as sr

T, P = 4, 16


def main(npz, seed, out_json, hidden_per_core=10, tsf=10):
    t0 = time.time()
    d = np.load(npz)
    w1, theta, w2 = d[f"w1_s{seed}"], float(d[f"theta_s{seed}"]), d[f"w2_s{seed}"]
    x = d["x_val"][d["nc02b_positions"]]
    a = np.stack([np.floor((t + 1) * x + 0.5) - np.floor(t * x + 0.5) for t in range(T)])
    spec, lay = sr.a1_spec(w1, theta, w2, a, T=T, P=P, hidden_per_core=hidden_per_core, time_scale_factor=tsf)
    sim, sim_mod = sb.import_sim()
    env = sb.environment_probe()
    objs = sb.build(sim, spec)
    sim.run(spec.run_ticks * spec.timestep_ms)
    res = {"seed": seed, "sim_module": sim_mod, "version_gate": sb.version_gate(env),
           "execution": sb.execution_mode(), "run_ticks": spec.run_ticks, "time_scale_factor": tsf,
           "hidden_neurons_per_core": hidden_per_core,
           "synapses": int(sum(len(p.conns) for p in spec.projections)),
           "projections": {p.label: int(len(p.conns)) for p in spec.projections},
           "toolchain_shifts": sb.toolchain_shifts(spec, objs), "ds_check": sb.ds_check(spec, objs),
           "encode_check": sb.encode_check(), "placement": sb.placement_summary()}
    try:
        from spinn_front_end_common.data import FecDataView as View
        run_dir = View.get_run_dir_path()
    except Exception:  # noqa: BLE001
        run_dir = "."
    sim.end()
    reps = {}
    for name in ("chip_sdram_usage_by_core.rpt", "routing_summary.rpt"):
        hits = glob.glob(os.path.join(run_dir, "**", name), recursive=True) or \
            glob.glob(os.path.join("reports", "**", name), recursive=True)
        if hits:
            reps[name] = open(hits[0]).read()
    res["reports"] = reps
    res["provenance"] = {k: v for k, v in sb.provenance(".").items() if k != "items"}
    res["status"] = "VIRTUAL BOARD MAPPING ONLY - NOT A HARDWARE RESULT" if res["execution"]["mode"] == "virtual" \
        else "UNEXPECTED: physical mode in a virtual check"
    res["runtime_s"] = time.time() - t0
    sb.write_json(out_json, res)
    print(res["status"], "ds_all_ok:", res["ds_check"]["all_ok"], "encode:", res["encode_check"]["all_equal"],
          "shifts:", {k: v["ring_buffer_shifts"] for k, v in res["toolchain_shifts"].items()},
          "app cores:", res["placement"]["application_cores"], "system cores placed:",
          res["placement"]["system_cores_placed"], res["placement"]["system_vertex_types"])


if __name__ == "__main__":
    extra = [int(v) for v in sys.argv[4:6]]
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], *extra)
