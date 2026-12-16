"""
Week 4b (fixed) -- Transpile AND submit against the SAME backend.

The previous bug: week5_transpile.py transpiled for FakeSherbrooke (gate set:
ecr, on a specific 127-qubit layout), but week5_submit_job.py then picked
whatever backend was least busy (ibm_marrakesh) and submitted the
FakeSherbrooke-shaped circuit there. Different chips can have different
native two-qubit gates and connectivity, so the circuit was rejected.

Fix: pick the backend FIRST, then transpile specifically for it, then submit
-- all in one script, so there's no window for the two to drift apart.

Still submits exactly ONE job (see the reasoning in the old week5_submit_job.py
docstring -- not repeated here, same logic: simulator-optimized parameters,
hardware only samples).

Adds mthree readout error mitigation: hardware measurement itself has a real
error rate (a qubit prepared as |1> is sometimes read as |0> and vice versa).
mthree calibrates this per-qubit and corrects the measured distribution --
distinct from (and on top of) the circuit/gate noise you're already
investigating by comparing hardware vs. simulator distributions.

REQUIRES, on your machine: a saved IBM Quantum account (see the old
week5_submit_job.py docstring for the one-time save_account call).

Run:
    python week5_hardware_run.py                       least busy backend, free layout (as before)
    python week5_hardware_run.py --backend ibm_kingston --layout 67,68,69,70,71,78
                                                       that device, on exactly that SET of physical qubits

A layout is only meaningful on the device it was measured on: qubit 67 of ibm_kingston and qubit 67 of ibm_fez
are different pieces of silicon with different calibrations (and possibly different connections). So --layout
should always be given together with --backend. By default the script keeps the SET of qubits and searches the
best ordering of the six qubits (an arbitrary ordering costs extra SWAPs: depth 313 and 121 CZ instead of about
250 and 105 for the same qubits on ibm_fez). --fixed-order uses the ordering exactly as given.

Every run also writes runs/hw6_hardware_result_<job id>.npz, so a later run can no longer overwrite the counts
of an earlier one (hw6_hardware_result.npz is still written, for the scripts that read it).
"""

import argparse
import datetime
import itertools
import json
import os

import numpy as np
import mthree
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

from week3_qaoa_circuit import cost_hamiltonian
from week3b_reps_sweep import best_over_restarts
import week3b_reps_sweep as sw

FINAL_REPS = 2
N_RESTARTS_FINAL = 3
SHOTS = 4096


def count_two_qubit(circ):
    return sum(v for k, v in circ.count_ops().items() if k in ("cx", "cz", "ecr", "rzz"))


def search_layout(qc, backend, qubits, keep=5):
    """Fix the SET of physical qubits and find the ordering that compiles best: all orderings are scored with a
    fast level-1 compile, the best few get a full level-3 compile."""
    cands = []
    for perm in itertools.permutations(qubits):
        t = generate_preset_pass_manager(optimization_level=1, backend=backend, seed_transpiler=42,
                                         initial_layout=list(perm)).run(qc)
        cands.append((count_two_qubit(t), t.depth(), list(perm)))
    cands.sort(key=lambda x: (x[0], x[1]))
    best = None
    for _, _, perm in cands[:keep]:
        t = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=42,
                                         initial_layout=perm).run(qc)
        key = (count_two_qubit(t), t.depth())
        if best is None or key < best[0]:
            best = (key, perm)
    return best[1], f"{best[0][0]} two-qubit gates, depth {best[0][1]}"


def parse_args():
    ap = argparse.ArgumentParser(description="One QAOA hardware job (week 5 circuit), raw and readout-mitigated.")
    ap.add_argument("--backend", help="backend name, e.g. ibm_kingston (default: the least busy one)")
    ap.add_argument("--layout", help="comma-separated physical qubits, e.g. 67,68,69,70,71,78 "
                                     "(device-specific: give --backend with it)")
    ap.add_argument("--fixed-order", action="store_true",
                    help="use --layout in exactly the order given instead of searching the best ordering")
    return ap.parse_args()


def main():
    args = parse_args()
    d = np.load("hw6_pipeline.npz")
    h, J, tickers = d["h"], d["J"], [str(t) for t in d["tickers"]]
    budget = int(d["budget"])
    n = len(tickers)
    H = cost_hamiltonian(h, J, n)

    layout_set = None
    if args.layout:
        layout_set = [int(q) for q in args.layout.split(",")]
        if len(layout_set) != n or len(set(layout_set)) != n:
            raise SystemExit(f"--layout needs {n} different physical qubits, got {layout_set}")

    # --- 1. Pick the backend FIRST ---
    service = QiskitRuntimeService()
    if args.backend:
        backend = service.backend(args.backend)
    else:
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=n)
    print(f"Selected backend: {backend.name} ({backend.num_qubits} qubits)")
    if layout_set and not args.backend:
        print(f"!! --layout {layout_set} is specific to one device, but the backend was chosen as 'least busy' "
              f"({backend.name}). Give --backend with the device these qubits were chosen on.")

    # --- 2. Optimize on the simulator (unchanged -- this part is fine) ---
    print(f"\nOptimizing at reps={FINAL_REPS} with {N_RESTARTS_FINAL} restarts...")
    rng = np.random.default_rng(0)
    orig_n_restarts, sw.N_RESTARTS = sw.N_RESTARTS, N_RESTARTS_FINAL
    ansatz, res, label = best_over_restarts(H, n, FINAL_REPS, rng)
    sw.N_RESTARTS = orig_n_restarts
    print(f"Final simulator energy: {res.fun:.4f} (best start: {label})")

    qc = ansatz.assign_parameters(res.x)
    qc.measure_all()

    # --- 3. Transpile for THIS SPECIFIC backend (the actual fix) ---
    print(f"\nTranspiling for {backend.name} specifically...")
    initial_layout = None
    if layout_set:
        if args.fixed_order:
            initial_layout, info = layout_set, "ordering exactly as given"
        else:
            initial_layout, info = search_layout(qc, backend, layout_set)
            print(f"Qubit set {sorted(layout_set)} fixed; searched the orderings -> {initial_layout} ({info})")
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                          initial_layout=initial_layout, seed_transpiler=42)
    else:
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=42)
    transpiled = pm.run(qc)
    ops = transpiled.count_ops()
    two_q = sum(v for k, v in ops.items() if k in ("cx", "cz", "ecr"))
    print(f"Transpiled: depth {transpiled.depth()}, two-qubit gates {two_q}, ops {ops}")

    physical_qubits = transpiled.layout.final_index_layout()[:n] if transpiled.layout else list(range(n))

    # --- 4. Calibrate readout error mitigation for the qubits we're using ---
    print(f"\nCalibrating readout error mitigation (mthree) for qubits {physical_qubits}...")
    mit = mthree.M3Mitigation(backend)
    mit.cals_from_system(physical_qubits)

    # --- 5. Submit ONE job ---
    sampler = SamplerV2(mode=backend)
    print(f"\nSubmitting ONE job, {SHOTS} shots, to {backend.name}...")
    job = sampler.run([transpiled], shots=SHOTS)
    print(f"Job ID: {job.job_id()} -- check status at https://quantum.ibm.com/jobs")
    active = sorted({transpiled.find_bit(q).index
                     for inst in transpiled.data if inst.operation.num_qubits == 2
                     for q in inst.qubits})
    try:
        cal_ts = str(backend.properties().last_update_date)
    except Exception as e:
        cal_ts = f"unavailable ({type(e).__name__})"
    print("cal:", cal_ts, "| measured qubits:", physical_qubits,
          "| 2Q-active qubits:", active, "| depth:", transpiled.depth())

    result = job.result()
    raw_counts = result[0].data.meas.get_counts()

    # --- 6. Apply error mitigation ---
    quasi_probs = mit.apply_correction(raw_counts, physical_qubits)

    def report(dist, label, is_quasi):
        print(f"\nTop 5 ({label}):")
        items = sorted(dist.items(), key=lambda kv: -kv[1])[:5]
        for bitstring, val in items:
            x = [int(b) for b in bitstring[::-1]]
            selected = [t for t, xi in zip(tickers, x) if xi == 1]
            feasible = len(selected) == budget
            shown = f"{val:.4f} (quasi-prob)" if is_quasi else f"{val} counts ({100*val/SHOTS:.1f}%)"
            print(f"  {bitstring}  {shown}  selected={selected}  feasible={feasible}")

    report(raw_counts, "raw hardware counts", is_quasi=False)
    report(dict(quasi_probs), "readout-error-mitigated", is_quasi=True)

    os.makedirs("runs", exist_ok=True)
    per_job = f"runs/hw6_hardware_result_{job.job_id()}.npz"
    for path in ("hw6_hardware_result.npz", per_job):
        np.savez(path, raw_counts=raw_counts, mitigated=dict(quasi_probs),
                 backend=backend.name, job_id=job.job_id())
    record = {
        "job_id": job.job_id(),
        "backend": backend.name,
        "submitted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "calibration_last_update": cal_ts,
        "shots": SHOTS,
        "reps": FINAL_REPS,
        "sim_energy": float(res.fun),
        "depth": transpiled.depth(),
        "two_qubit_gates": two_q,
        "measured_qubits": [int(q) for q in physical_qubits],
        "active_2q_qubits": [int(q) for q in active],
        "initial_layout": [int(q) for q in initial_layout] if initial_layout else None,
        "layout_requested": layout_set,
        "raw_counts": {k: int(v) for k, v in raw_counts.items()},
        "mitigated": {k: float(v) for k, v in quasi_probs.items()},
    }
    with open(f"runs/{backend.name}_{job.job_id()}.json", "w") as f:
        json.dump(record, f, indent=1)
    print(f"\nSaved to hw6_hardware_result.npz and {per_job}")
    print("Compare 'raw hardware counts' against the simulator distribution from "
          "week4_six_stock_pipeline.py (reps=2) for the full noise picture: "
          "simulator -> raw hardware is gate/decoherence noise, "
          "raw -> mitigated isolates readout error specifically.")


if __name__ == "__main__":
    main()
