"""NC-02A (R4/R5): isolated deployment path for NetSpec networks on sPyNNaker.

This replaces nothing in neurocuda/backends/spinnaker.py (the legacy backend is
left untouched and must not be used for NC-02B). It turns a
stream_reference.NetSpec into a PyNN network, records everything the reference
predicts, and provides the checks a run needs before any result is believed:

* environment_probe(): software versions as installed where the job runs;
* version_gate(): the matched reference is valid for sPyNNaker 1!7.4.1 only;
* execution_mode(): 'virtual' or 'physical' from the toolchain's own state, so
  a virtual-board run can never be reported as a hardware result;
* ds_check(): reads the data-specification database the toolchain generated and
  compares the ring-buffer shifts, buffer size, late-spike flag, neuron
  parameters and every 16-bit synaptic word with the values the reference used;
* extract(): raw recordings (s16.15 integers) with the tick of every value;
* provenance(): every provenance counter the toolchain stored, plus the subset
  that must be zero for an accepted run.

Only numpy and the sPyNNaker/PyNN installation are needed (no torch).
"""
from __future__ import annotations

import glob
import json
import os
import platform
import sqlite3
import subprocess
import sys
from collections import Counter

import numpy as np

import stream_reference as sr

MATCHED_SPYNNAKER = "1!7.4.1"
# provenance descriptions whose value must be 0 (case-insensitive substring match)
MUST_BE_ZERO = ("saturat", "lost", "late", "skipped", "over_ran", "overran", "overload", "dropped",
                "dumped", "invalid", "error", "failed", "missed", "discard")
INFORMATIONAL = ("max_filled", "max_backgrounds_queued", "max_dmas", "total_pre_synaptic_events",
                 "max_spikes", "max_flushed")


def import_sim():
    try:
        import pyNN.spiNNaker as sim  # noqa: N813  (EBRAINS installs this alias)
        return sim, "pyNN.spiNNaker"
    except ImportError:
        import spynnaker.pyNN as sim
        return sim, "spynnaker.pyNN"


def _version(mod):
    try:
        m = __import__(mod, fromlist=["__version__"])
        return getattr(m, "__version__", None)
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {type(exc).__name__}"


def environment_probe():
    env = {"python": sys.version, "platform": platform.platform(), "executable": sys.executable,
           "numpy": np.__version__, "cwd": os.getcwd()}
    for mod in ("spynnaker._version", "spinn_front_end_common._version", "spinnman._version",
                "pacman._version", "spinn_machine._version", "spinn_utilities._version", "pyNN"):
        env[mod.split(".")[0]] = _version(mod)
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120)
        env["pip_freeze"] = out.stdout.splitlines()
    except Exception as exc:  # noqa: BLE001
        env["pip_freeze"] = [f"unavailable: {exc}"]
    return env


def version_gate(env):
    v = env.get("spynnaker")
    ok = v == MATCHED_SPYNNAKER
    return {"installed_spynnaker": v, "matched_reference_version": MATCHED_SPYNNAKER, "matched": ok,
            "action": "proceed" if ok else
            "STOP: a different sPyNNaker version needs a compatibility review before results are compared"}


def _cfg(section, option):
    from spinn_utilities.config_holder import get_config_str_or_none
    try:
        return get_config_str_or_none(section, option)
    except Exception:  # noqa: BLE001
        return None


def execution_mode():
    """Decided from the toolchain state after sim.run(), before sim.end()."""
    from spinn_front_end_common.data import FecDataView as View
    virtual_cfg = str(_cfg("Machine", "virtual_board")).lower() in ("true", "1", "yes")
    has_txrx = bool(View.has_transceiver()) if hasattr(View, "has_transceiver") else False
    info = {"virtual_board_config": virtual_cfg, "has_transceiver": has_txrx}
    try:
        m = View.get_machine()
        info["machine"] = {"n_chips": m.n_chips, "version": str(getattr(m, "version", "")),
                           "ethernet_chips": [(c.x, c.y, c.ip_address) for c in m.ethernet_connected_chips]}
    except Exception as exc:  # noqa: BLE001
        info["machine"] = f"unavailable: {exc}"
    info["mode"] = "physical" if (has_txrx and not virtual_cfg) else "virtual"
    return info


# ------------------------------------------------------------------ build and record
def build(sim, spec: sr.NetSpec):
    sim.setup(timestep=spec.timestep_ms, time_scale_factor=spec.time_scale_factor)
    objs = {}
    for s in spec.sources:
        times = [[float(t) * spec.timestep_ms for t in sorted(ts)] for ts in s.spike_ticks]
        objs[s.name] = sim.Population(s.n, sim.SpikeSourceArray(spike_times=times), label=s.name)
    for p in spec.populations:
        c = p.cell
        cell = sim.IF_curr_delta(tau_m=c.tau_m, cm=c.cm, v_rest=c.v_rest, v_reset=c.v_reset, v_thresh=c.v_thresh,
                                 tau_refrac=c.tau_refrac, i_offset=c.i_offset)
        extra = {"max_expected_summed_weight": [float(v) for v in p.max_summed], **p.hw_params}
        if p.neurons_per_core:
            extra["neurons_per_core"] = int(p.neurons_per_core)
        pop = sim.Population(p.n, cell, label=p.name, additional_parameters=extra,
                             initial_values={"v": c.v_rest if c.v_init is None else c.v_init})
        pop.record(list(p.record))
        objs[p.name] = pop
    for pr in spec.projections:
        if not len(pr.conns):
            continue
        rows = [(int(a), int(b), float(w), float(d) * spec.timestep_ms) for a, b, w, d in pr.conns]
        sim.Projection(objs[pr.pre], objs[pr.post], sim.FromListConnector(rows), receptor_type=pr.receptor,
                       label=pr.label or None)
    return objs


def _raw(values):
    r = np.asarray(values, dtype=np.float64) * 32768.0
    q = np.round(r).astype(np.int64)
    return q, float(np.abs(r - q).max()) if r.size else 0.0


def extract(objs, spec: sr.NetSpec):
    """Raw recordings: spikes as (tick, neuron) pairs, analog signals as int64 raw s16.15 with ticks."""
    out, notes = {}, {}
    for p in spec.populations:
        blk = objs[p.name].get_data(list(p.record))
        seg = blk.segments[0]
        if "spikes" in p.record:
            pairs = []
            for i, st in enumerate(seg.spiketrains):
                for t in np.asarray(st.times.rescale("ms").magnitude):
                    pairs.append((int(round(t / spec.timestep_ms)), int(st.annotations.get("source_index", i))))
            out[f"{p.name}.spikes"] = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
        for sig in seg.analogsignals:
            name = sig.name
            ticks = np.round(np.asarray(sig.times.rescale("ms").magnitude) / spec.timestep_ms).astype(np.int64)
            raw, err = _raw(sig.magnitude)
            out[f"{p.name}.{name}"] = raw
            out[f"{p.name}.{name}.ticks"] = ticks
            notes[f"{p.name}.{name}"] = {"max_abs_non_integer_raw": err, "shape": list(raw.shape)}
    return out, notes


# ------------------------------------------------------------------ toolchain data check
def _placements():
    from spinn_front_end_common.data import FecDataView as View
    it = getattr(View, "iterate_placemements", None) or getattr(View, "iterate_placements")
    return list(it())


def placement_summary():
    rows = []
    for pl in _placements():
        v = pl.vertex
        app = getattr(v, "app_vertex", None)
        rows.append({"x": pl.x, "y": pl.y, "p": pl.p, "vertex": type(v).__name__,
                     "label": str(getattr(app, "label", None) or getattr(v, "label", "")),
                     "slice": str(getattr(v, "vertex_slice", ""))})
    app_types = ("PopulationMachineVertex", "SpikeSourceArrayMachineVertex")
    return {"placements": rows,
            "application_cores": sum(r["vertex"] in app_types for r in rows),
            "system_cores_placed": sum(r["vertex"] not in app_types for r in rows),
            "system_vertex_types": sorted({r["vertex"] for r in rows if r["vertex"] not in app_types}),
            "chips_used": sorted({(r["x"], r["y"]) for r in rows})}


def _expected_words(spec, pop_name, lo, hi, shifts, nb, tb=1):
    words = Counter()
    for pr in spec.projections:
        if pr.post != pop_name or not len(pr.conns):
            continue
        r = sr.RECEPTORS.index(pr.receptor)
        q = sr.weight_words(pr.conns[:, 2], shifts[r])
        post = pr.conns[:, 1].astype(np.int64)
        sel = (post >= lo) & (post < hi)
        w = ((q[sel] & 0xFFFF) << 16) | (pr.conns[sel, 3].astype(np.int64) << (nb + tb)) | (r << nb) | (post[sel] - lo)
        words.update(int(v) for v in w)
    return words


def ds_check(spec: sr.NetSpec, objs):
    """Compare the toolchain-generated region data with the reference's values."""
    from spinn_front_end_common.data import FecDataView as View
    path = View.get_ds_database_path()
    con = sqlite3.connect(path)
    regions = {}
    query = "SELECT x, y, p, region_num, content FROM region WHERE content IS NOT NULL"
    for x, y, p, rn, content in con.execute(query):
        regions.setdefault((x, y, p), {})[rn] = bytes(content)
    con.close()
    app_of = {id(objs[p.name]._vertex): p.name for p in spec.populations}  # private API, read-only
    report = {"ds_database": os.path.basename(path), "cores": []}
    all_ok = True
    for pl in _placements():
        name = app_of.get(id(getattr(pl.vertex, "app_vertex", None)))
        if name is None:
            continue
        pop = spec.pop(name)
        sl = pl.vertex.vertex_slice
        lo, hi = int(sl.lo_atom), int(sl.hi_atom) + 1
        reg = regions.get((pl.x, pl.y, pl.p), {})
        core = {"population": name, "core": [pl.x, pl.y, pl.p], "slice": [lo, hi]}
        sp = np.frombuffer(reg.get(4, b""), dtype="<u4")
        if sp.size >= 9:
            core["synapse_params"] = {"n_neurons": int(sp[0]), "n_synapse_types": int(sp[1]),
                                      "log_n_neurons": int(sp[2]), "log_n_synapse_types": int(sp[3]),
                                      "log_max_delay": int(sp[4]), "drop_late_packets": int(sp[5]),
                                      "incoming_spike_buffer_size": int(sp[6]),
                                      "ring_buffer_shifts": [int(v) for v in sp[7:7 + int(sp[1])]]}
        want_shifts = spec.shifts(name)
        core["reference_shifts"] = want_shifts
        core["shifts_match"] = core.get("synapse_params", {}).get("ring_buffer_shifts") == want_shifts
        hw = pop.hw_params
        if "incoming_spike_buffer_size" in hw:
            core["buffer_size_match"] = core.get("synapse_params", {}).get(
                "incoming_spike_buffer_size") == hw["incoming_spike_buffer_size"]
        mat = Counter(int(v) for v in np.frombuffer(reg.get(6, b""), dtype="<u4"))
        best = None
        for nb in range(0, 13):
            exp = _expected_words(spec, name, lo, hi, want_shifts, nb)
            missing = sum(max(0, c - mat.get(w, 0)) for w, c in exp.items())
            if best is None or missing < best[1]:
                best = (nb, missing, sum(exp.values()))
        core["synaptic_words_expected"] = best[2]
        core["synaptic_words_missing_from_matrix"] = best[1]
        core["neuron_id_bits_matched"] = best[0]
        enc = sr.encoded_cell(pop.cell, spec.timestep_ms)
        blob = b"".join(reg.get(k, b"") for k in sorted(reg) if k not in (6,))
        ints = Counter(int(v) for v in np.frombuffer(blob[: len(blob) // 4 * 4], dtype="<i4"))
        core["neuron_param_raw_found"] = {k: bool(ints.get(enc[k], 0)) for k in
                                          ("v_rest", "v_thresh", "v_reset", "tau_m", "cm", "ts", "v_init")}
        ok = (core["shifts_match"] and core["synaptic_words_missing_from_matrix"] == 0
              and core.get("buffer_size_match", True) and all(core["neuron_param_raw_found"].values()))
        core["ok"] = bool(ok)
        all_ok &= ok
        report["cores"].append(core)
    report["all_ok"] = bool(all_ok and report["cores"])
    return report


def toolchain_shifts(spec, objs):
    out = {}
    for p in spec.populations:
        v = objs[p.name]._vertex  # private API, read-only
        sh = v.get_ring_buffer_shifts()
        out[p.name] = {"ring_buffer_shifts": [int(i) for i in sh],
                       "weight_scales": [float(i) for i in v.get_weight_scales(sh)],
                       "reference_shifts": spec.shifts(p.name)}
    return out


def encode_check():
    """Toolchain DataType.S1615 vs stream_reference.s1615 on edge values."""
    from spinn_front_end_common.interface.ds import DataType
    vals = [0.0, 2.0 ** -5, 1.0, 0.5 * 2 ** -15, 1.5 * 2 ** -15, 60000.0, -3.25, 5.891582489013672,
            5.891582489013672 / 2, 5.72975492477417, 5.72975492477417 / 2, 5.868888854980469, 5.868888854980469 / 2]
    rows = [(v, DataType.S1615.encode_as_int(v), sr.s1615(v)) for v in vals]
    return {"values": rows, "all_equal": all(a == b for _, a, b in rows)}


# ------------------------------------------------------------------ provenance
def provenance(search_dir="."):
    """Read every provenance table from the sqlite databases sPyNNaker wrote."""
    dbs = sorted(set(glob.glob(os.path.join(search_dir, "**", "*.sqlite3"), recursive=True)))
    items, files = [], []
    for db in dbs:
        try:
            con = sqlite3.connect(db)
            tabs = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")]
            for t in tabs:
                if not t.endswith("provenance") and not t.endswith("provenance_view"):
                    continue
                if t == "core_provenance" and "core_provenance_view" in tabs:
                    continue
                cols = [c[1] for c in con.execute(f"PRAGMA table_info({t})")]
                if "description" not in cols:
                    continue
                for row in con.execute(f"SELECT * FROM {t}"):
                    d = dict(zip(cols, row))
                    d["_table"], d["_db"] = t, os.path.relpath(db, search_dir)
                    items.append(d)
            files.append(os.path.relpath(db, search_dir))
            con.close()
        except sqlite3.Error as exc:
            files.append(f"{db}: {exc}")
    bad = []
    for d in items:
        desc = str(d.get("description", "")).lower()
        val = d.get("the_value", d.get("value"))
        if any(k in desc for k in MUST_BE_ZERO) and not any(k in desc for k in INFORMATIONAL):
            try:
                if float(val) != 0:
                    bad.append(d)
            except (TypeError, ValueError):
                pass
    return {"databases": files, "n_items": len(items), "nonzero_must_be_zero": bad, "items": items}


def write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
