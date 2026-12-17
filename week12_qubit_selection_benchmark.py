"""
week12_qubit_selection_benchmark.py -- a safe, heavily scaled-down version of IBM's
"Real-time benchmarking for qubit selection" tutorial, sized for the Open plan.

WHY THE ORIGINAL TUTORIAL IS EXPENSIVE (not a bug, just scaled for a bigger plan):
it forces min_num_qubits=127 (the whole chip), runs single-qubit RB out to length 500
(500 Clifford layers -- very deep circuits), and compares Bell-state fidelity on chains
up to 127 qubits long with dynamical decoupling enabled. Width x depth x shots is what
actually costs QPU time -- the circuit COUNT (~210 across two jobs) was never huge.

WHAT IS DIFFERENT HERE:
- A small, hand-picked qubit subset (default 6, hard-capped at 12) instead of the full
  backend. Picking is FREE (reads backend.properties()/coupling_map, no QPU time) and
  greedily favours low readout error and long T1/T2 in TODAY's calibration -- so it
  actively steers away from whatever the worst qubits are right now, the same way you'd
  want to avoid a qubit like the one you found earlier (marrakesh qubit 13).
- Transpilation is pinned to exactly that qubit subset (initial_layout=qubits), so width
  never silently grows back to the full chip.
- Two-qubit RB is OFF by default (--include-2q-rb to enable) -- the most circuit-heavy
  part of the suite and the least essential for a quick check.
- RB lengths default to [10, 30] (not [10, 100, 500]); Bell-chain lengths default to
  [2, 4, 6] (not up to 127); n_trials is still 3 by default but hard-capped at 3.
- Nothing runs on hardware without BOTH --submit on the command line AND typing RUN at
  an interactive prompt that shows the exact circuit count first. Metadata-only calls
  (--list-backends, and the dry-run plan itself) never need --submit: they query free
  backend/calibration data, not the QPU, and are always safe to run -- including right
  now, before your runtime resets.
- Every submitted job is logged to week12_runs.jsonl (time, backend, kind, qubits,
  n_circuits, shots, job id(s)), the same pattern as week11_backend_benchmark.py, so
  usage can be audited afterwards.

IMPORTANT REFRAMING: for picking good qubits before an ordinary run (week5/week11), you
do NOT need to pay for new characterization at all -- reading today's already-published
calibration (free) and picking qubits from it, which is exactly what --list-backends /
the dry-run plan below already does, gets you most of the benefit for nothing. The paid
real-time re-characterization (T1/T2/RB re-measurement) below is worth its QPU cost
mainly when you suspect the published calibration is stale or wrong (like the marrakesh
qubit-13 drift), not as a routine warm-up before every single run.

This closely follows the original tutorial's logic for the characterization-and-update
step, but has NOT been run against the real IBM API or qiskit-experiments in this
environment (no network access here) -- only the dry-run arithmetic (qubit picking,
circuit-count plan) has been tested. Run the dry run first (no --submit, free, works
right now) and check the printed plan carefully before ever adding --submit.

Requires: qiskit-ibm-runtime, qiskit-experiments, rustworkx (same as the tutorial).

Typical use:
    python week12_qubit_selection_benchmark.py --list-backends
    python week12_qubit_selection_benchmark.py --backend ibm_marrakesh --n-qubits 6
        (dry run: shows the picked qubits and the exact circuit/shot counts --
         submits NOTHING, costs no QPU time, safe to run anytime)
    python week12_qubit_selection_benchmark.py --backend ibm_marrakesh --n-qubits 6 --submit
        (same plan, but asks for typed confirmation before each real submission)
"""
import argparse
import copy
import json
import os
import sys
from datetime import datetime, timezone

LOG_FILE = "week12_runs.jsonl"
HARD_MAX_QUBITS = 12
HARD_MAX_TRIALS = 3
HARD_MAX_CIRCUITS_PER_JOB = 80  # refuse anything bigger without an explicit override


def log(entry):
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")


def pick_qubits(backend, n):
    """FREE (no QPU time): greedily pick a connected PATH of n qubits (consecutive
    entries are always real couplers -- required because the Bell-chain circuit below
    applies cx(i, i+1) along this list) favouring low readout error and long T1/T2 in
    TODAY's calibration. Extends from whichever end has the better next neighbour, so
    it steps around branch points (a qubit with 3 neighbours, common on heavy-hex
    layouts) instead of detouring onto a side branch that isn't adjacent to what comes
    next in the list. Good enough for a warm-up check -- not a substitute for a
    thorough search."""
    import rustworkx as rx  # noqa: F401  (imported for the user's own extensions)
    props = backend.properties()
    graph = backend.coupling_map.graph.to_undirected(multigraph=False)

    def score(q):
        try:
            ro = props.readout_error(q)
        except Exception:
            ro = 0.05
        try:
            t1, t2 = props.t1(q), props.t2(q)
        except Exception:
            t1, t2 = 100e-6, 100e-6
        return ro - 1e-7 * (t1 + t2)  # lower is better

    def grow(start):
        """Greedily extend a path from `start` by always adding, at either end, the
        best-scoring unvisited neighbour. Returns the longest path it could reach."""
        path = [start]
        while len(path) < n:
            candidates = []
            for end_pos, end in ((0, path[0]), (-1, path[-1])):
                for nb in graph.neighbors(end):
                    if nb not in path:
                        candidates.append((score(nb), end_pos, nb))
            if not candidates:
                break  # dead end on both sides -- this start can't reach n qubits
            _, end_pos, nb = min(candidates, key=lambda c: c[0])
            if end_pos == 0:
                path.insert(0, nb)
            else:
                path.append(nb)
        return path

    # Try starts in order of score: the single best-scoring qubit might be a dead-end
    # leaf with nowhere to grow (a known-good but isolated-looking qubit), so fall back
    # to the next-best start rather than giving up immediately.
    nodes = sorted(graph.node_indices(), key=score)
    best = []
    for start in nodes:
        path = grow(start)
        if len(path) >= n:
            return path
        if len(path) > len(best):
            best = path
    raise RuntimeError(f"could only find a connected PATH of {len(best)} qubits on this "
                       f"backend (tried every qubit as a starting point), wanted {n}")


def edges_within(backend, qubits):
    qs = set(qubits)
    graph = backend.coupling_map.graph.to_undirected(multigraph=False)
    return [tuple(sorted(e)) for e in graph.edge_list() if e[0] in qs and e[1] in qs]


def colour_edges(edges):
    """Greedy edge colouring: edges sharing a qubit never land in the same colour group,
    so each group can run as one ParallelExperiment (no 'Duplicate qubits' error). A
    straight path (what pick_qubits returns) always colours in 2 groups; this is kept
    general in case --qubits is given manually and isn't a simple path."""
    groups = []
    for e in edges:
        for g in groups:
            if not any(set(e) & set(g_edge) for g_edge in g):
                g.append(e)
                break
        else:
            groups.append([e])
    return groups


def build_plan(args, backend):
    """Pure arithmetic plus free metadata calls -- no QPU time, always safe to run."""
    qubits = args.qubits if args.qubits else pick_qubits(backend, args.n_qubits)
    edges = edges_within(backend, qubits)

    n_t1 = len(args.t1_delays)
    n_t2 = len(args.t1_delays)
    n_ro = 2  # LocalReadoutError: one all-0 and one all-1 calibration circuit
    n_1q_rb = len(args.rb_lengths) * args.rb_samples
    n_colour_groups = len(colour_edges(edges)) if edges else 0
    n_2q_rb = (len(args.rb_lengths) * args.rb_samples * n_colour_groups) if args.include_2q_rb else 0
    n_char = n_t1 + n_t2 + n_ro + n_1q_rb + n_2q_rb

    chain_lengths = [c for c in args.chain_lengths if c <= len(qubits)]
    dropped = [c for c in args.chain_lengths if c > len(qubits)]
    n_bell = 2 * len(chain_lengths)  # original + updated, per length
    n_main = n_bell * args.n_trials

    return dict(qubits=qubits, edges=edges, chain_lengths=chain_lengths, dropped=dropped,
                n_char=n_char, n_main=n_main, shots=args.shots,
                breakdown=dict(t1=n_t1, t2=n_t2, readout=n_ro, rb1q=n_1q_rb, rb2q=n_2q_rb,
                               bell_per_trial=n_bell, trials=args.n_trials))


def print_plan(plan):
    b = plan["breakdown"]
    print(f"Qubits ({len(plan['qubits'])}): {plan['qubits']}")
    print(f"Couplers within this subset: {plan['edges']}")
    if plan["dropped"]:
        print(f"Dropped chain length(s) longer than the qubit subset: {plan['dropped']}")
    print(f"Bell-chain lengths tested: {plan['chain_lengths']}")
    print("\nCharacterization circuits (job 1):")
    print(f"  T1 {b['t1']}  T2 {b['t2']}  readout-cal {b['readout']}  "
          f"1Q-RB {b['rb1q']}  2Q-RB {b['rb2q']}  ->  total {plan['n_char']}")
    print(f"Main comparison circuits (job 2, x{b['trials']} trials): "
          f"{b['bell_per_trial']} per trial  ->  total {plan['n_main']}")
    print(f"Shots per circuit: {plan['shots']}")
    total = plan["n_char"] + plan["n_main"]
    print(f"\nGRAND TOTAL circuits this would submit: {total} "
          f"({plan['n_char']} characterization + {plan['n_main']} comparison)")
    print("Reference point: a 6-qubit, 4096-shot, depth-256 QAOA job you ran earlier cost "
          "3 seconds of QPU charge time. This plan's circuits are far shallower and "
          "narrower than the original tutorial's -- but this is a circuit COUNT, not a "
          "time estimate. Check the actual qpu_charge_time after each job (job.metrics()).")
    return total


def confirm(total_circuits):
    if total_circuits > HARD_MAX_CIRCUITS_PER_JOB and "--i-have-checked-this" not in sys.argv:
        print(f"\nREFUSING: {total_circuits} circuits exceeds the safety cap of "
              f"{HARD_MAX_CIRCUITS_PER_JOB}. Lower --n-qubits / --rb-lengths / "
              "--rb-samples / --n-trials, or re-run with --i-have-checked-this if this "
              "is deliberate.")
        return False
    ans = input("\nType RUN to submit this to real hardware, anything else to cancel: ")
    return ans.strip() == "RUN"


def run_qaoa_compare(args, backend):
    """Run the REAL QAOA circuit (same instance as week5/week11) twice in ONE job:
    once with the transpiler pinned to pick_qubits()'s live-calibration choice
    (initial_layout), once left fully free to pick its own layout (the week5 default).
    Compares energy/retention -- isolates the value of smart qubit CHOICE, as opposed
    to --include-2q-rb which tests the value of fresh re-characterization. Reuses
    week11_backend_benchmark.py's own QAOASim/rule_params/circuit-building so the
    numbers are directly comparable to the existing series."""
    import numpy as np
    import week11_backend_benchmark as w
    from qiskit.circuit.library import QAOAAnsatz
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2
    from week3_qaoa_circuit import cost_hamiltonian

    d = np.load(args.data)
    h, J = d["h"], d["J"]
    n = len(h)
    tickers = [str(t) for t in d["tickers"]]
    budget = int(d["budget"])
    if args.n_qubits != n:
        print(f"Note: --n-qubits ignored here; the instance in {args.data} has {n} "
              f"qubits, using that.")

    picked = args.qubits if args.qubits else pick_qubits(backend, n)
    H = cost_hamiltonian(h, J, n)
    sim = w.QAOASim(h, J, 2)
    scale = float(np.sqrt(np.sum(h ** 2) + np.sum(J ** 2)))
    params, _ = w.rule_params(sim, scale)
    ansatz = QAOAAnsatz(cost_operator=H, reps=2)
    # Bind by NAME, not by position: QAOAAnsatz.parameters is not guaranteed to be in
    # [gamma0, gamma1, beta0, beta1] order. This mirrors week11_backend_benchmark.py's
    # own binding exactly, so the two scripts build the identical circuit.
    binding = {}
    for q in ansatz.parameters:
        k = int("".join(ch for ch in q.name if ch.isdigit()))
        is_gamma = "\u03b3" in q.name or "gamma" in q.name.lower()
        binding[q] = params[k] if is_gamma else params[2 + k]
    ansatz = ansatz.decompose(reps=2).assign_parameters(binding)
    ansatz.measure_all()

    pm_pinned = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                             initial_layout=picked, seed_transpiler=42)
    pm_default = generate_preset_pass_manager(optimization_level=3, backend=backend,
                                              seed_transpiler=42)
    qc_pinned = pm_pinned.run(ansatz)
    qc_default = pm_default.run(ansatz)

    def summarise(label, qc):
        ops = qc.count_ops()
        twoq = sum(v for k, v in ops.items() if k in ("cx", "cz", "ecr"))
        print(f"  {label}: depth {qc.depth()}, two-qubit gates {twoq}")
        return twoq

    print(f"Instance: {tickers}, budget {budget}, n={n}")
    print(f"Pinned layout (live calibration, pick_qubits): {picked}")
    tq_pinned = summarise("pinned ", qc_pinned)
    tq_default = summarise("default", qc_default)
    print(f"\nGRAND TOTAL circuits this would submit: 2 (one job, {args.shots} shots each)")
    print("This submits the ACTUAL QAOA circuit, same cost class as a week5/week11 run "
          "(~3s QPU charge each last time this was measured) -- about 2x that for both "
          "circuits in one job.")

    if not args.submit:
        print("\nDry run only (pass --submit to go further). Nothing was sent to hardware.")
        return
    if not confirm(2):
        print("Cancelled.")
        return

    sampler = SamplerV2(mode=backend)
    t0 = datetime.now(timezone.utc)
    job = sampler.run([qc_pinned, qc_default], shots=args.shots)
    print(f"Job ID: {job.job_id()}")
    res = job.result()

    diag = np.asarray(sim.diag, dtype=float)
    feasible = np.array([bin(k).count("1") == budget for k in range(2 ** n)])

    def stats(counts):
        tot = sum(counts.values())
        p = np.zeros(2 ** n)
        for b, c in counts.items():
            p[int(b, 2)] += c / tot
        return float(p @ diag), float(p[feasible].sum())

    e_pinned, pf_pinned = stats(res[0].data.meas.get_counts())
    e_default, pf_default = stats(res[1].data.meas.get_counts())
    log(dict(time=t0.isoformat(), backend=backend.name, kind="qaoa_compare",
             pinned_qubits=picked, shots=args.shots, job_id=job.job_id(),
             e_pinned=e_pinned, e_default=e_default,
             pf_pinned=pf_pinned, pf_default=pf_default,
             twoq_pinned=tq_pinned, twoq_default=tq_default))

    print(f"\nEnergy   pinned (live-calibration qubits):   {e_pinned:.4f}  "
          f"(P(feasible) {pf_pinned:.3f})")
    print(f"Energy   default (standard transpiler):       {e_default:.4f}  "
          f"(P(feasible) {pf_default:.3f})")
    print(f"Difference (pinned - default): {e_pinned - e_default:+.4f}")
    print("A single job is one data point, not a finding -- repeat on a few days before "
          "drawing a conclusion, the same way week11's series was built up.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--backend")
    ap.add_argument("--list-backends", action="store_true",
                    help="free: list operational backends and their queue length")
    ap.add_argument("--n-qubits", type=int, default=6)
    ap.add_argument("--qubits", type=int, nargs="+",
                    help="use these exact physical qubits instead of auto-picking")
    ap.add_argument("--chain-lengths", type=int, nargs="+", default=[2, 4, 6])
    ap.add_argument("--rb-lengths", type=int, nargs="+", default=[10, 30])
    ap.add_argument("--rb-samples", type=int, default=5)
    ap.add_argument("--t1-delays", type=float, nargs="+", default=[1e-6, 40e-6, 200e-6])
    ap.add_argument("--include-2q-rb", action="store_true",
                    help="off by default: the most circuit-heavy part of the suite")
    ap.add_argument("--n-trials", type=int, default=1)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--submit", action="store_true",
                    help="without this, only prints the plan -- no QPU time used")
    ap.add_argument("--qaoa-compare", action="store_true",
                    help="run the REAL QAOA circuit twice back to back: once pinned to "
                         "the live-calibration-picked qubits, once left to the default "
                         "transpiler -- tests whether smart qubit choice helps, as "
                         "opposed to re-characterization (which --include-2q-rb tests)")
    ap.add_argument("--data", default="hw6_pipeline.npz",
                    help="only used with --qaoa-compare: same instance file as "
                         "week5/week11 (h, J, tickers, budget)")
    args = ap.parse_args()

    if args.n_qubits > HARD_MAX_QUBITS:
        raise SystemExit(f"--n-qubits capped at {HARD_MAX_QUBITS} for the Open plan.")
    if args.n_trials > HARD_MAX_TRIALS:
        raise SystemExit(f"--n-trials capped at {HARD_MAX_TRIALS} for the Open plan.")

    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()

    if args.list_backends:
        print(f"{'backend':18s} {'qubits':>6s} {'pending jobs':>13s}")
        for b in service.backends(simulator=False, operational=True):
            print(f"{b.name:18s} {b.num_qubits:6d} {b.status().pending_jobs:13d}")
        return

    backend = service.backend(args.backend) if args.backend else \
        service.least_busy(operational=True, simulator=False)
    print(f"Backend: {backend.name} ({backend.num_qubits} qubits total, "
          f"{backend.status().pending_jobs} pending jobs) -- metadata only, no QPU time.\n")

    if args.qaoa_compare:
        run_qaoa_compare(args, backend)
        return

    plan = build_plan(args, backend)
    total = print_plan(plan)

    if not args.submit:
        print("\nDry run only (pass --submit to go further). Nothing was sent to hardware.")
        return

    if not confirm(total):
        print("Cancelled.")
        return

    # ---- real submission, in two separately-logged jobs -------------------------------
    from qiskit import QuantumCircuit
    from qiskit.transpiler import generate_preset_pass_manager, InstructionProperties
    from qiskit.quantum_info import hellinger_fidelity
    from qiskit_experiments.library import T1, T2Hahn, LocalReadoutError, StandardRB
    from qiskit_experiments.framework import BatchExperiment, ParallelExperiment
    from qiskit_ibm_runtime import SamplerV2
    import numpy as np

    def as_list(x):
        """Some qiskit-experiments versions return the bare AnalysisResult instead of a
        one-item list when only a single result matches a name -- normalise here so
        every analysis_results(...) call below can be indexed/looped the same way."""
        return x if isinstance(x, list) else [x]

    qubits, edges = plan["qubits"], plan["edges"]
    sampler = SamplerV2(mode=backend)
    sampler.options.environment.job_tags = ["week12_qubit_selection"]

    # --- characterization job ---
    batches = [
        ParallelExperiment([T1(physical_qubits=[q], delays=args.t1_delays) for q in qubits],
                           backend, analysis=None),
        ParallelExperiment([T2Hahn(physical_qubits=[q], delays=args.t1_delays) for q in qubits],
                           backend, analysis=None),
        LocalReadoutError(qubits),
        ParallelExperiment([StandardRB(physical_qubits=[q], lengths=args.rb_lengths,
                                       num_samples=args.rb_samples) for q in qubits],
                           backend, analysis=None),
    ]
    if args.include_2q_rb and edges:
        for group in colour_edges(edges):
            batches.append(ParallelExperiment(
                [StandardRB(physical_qubits=list(e), lengths=args.rb_lengths,
                            num_samples=args.rb_samples) for e in group],
                backend, analysis=None))
    batches_exp = BatchExperiment(batches, backend, flatten_results=True, analysis=None)

    t0 = datetime.now(timezone.utc)
    data = batches_exp.run(sampler=sampler, shots=args.shots).block_for_results()
    log(dict(time=t0.isoformat(), backend=backend.name, kind="characterization",
             qubits=qubits, n_circuits=plan["n_char"], shots=args.shots))
    print(f"\nCharacterization done ({t0.isoformat()}).")

    target = copy.deepcopy(backend.target)
    for r in as_list(data.analysis_results("EPG_sx")):
        target.update_instruction_properties(
            "sx", (r.device_components[0].index,),
            InstructionProperties(error=r.value.nominal_value))
    for r in as_list(data.analysis_results("EPG_x")):
        target.update_instruction_properties(
            "x", (r.device_components[0].index,),
            InstructionProperties(error=r.value.nominal_value))
    readout_data = as_list(data.analysis_results("Local Readout Mitigator"))[0]
    for q in qubits:
        m = readout_data.value.assignment_matrix(q)
        target.update_instruction_properties(
            "measure", (q,), InstructionProperties(error=(m[0, 1] + m[1, 0]) / 2))
    for r in as_list(data.analysis_results("T1")):
        target.qubit_properties[r.device_components[0].index].t1 = r.value.nominal_value
    for r in as_list(data.analysis_results("T2")):
        target.qubit_properties[r.device_components[0].index].t2 = r.value.nominal_value
    if args.include_2q_rb and edges:
        for r in as_list(data.analysis_results("EPG_cz")):
            qs = tuple(c.index for c in r.device_components)
            try:
                target.update_instruction_properties(
                    "cz", qs, InstructionProperties(error=r.value.nominal_value))
            except (KeyError, ValueError):
                target.update_instruction_properties(
                    "cz", qs[::-1], InstructionProperties(error=r.value.nominal_value))

    # --- Bell-chain comparison: original (published calibration) vs updated (just now) ---
    ideal_dist = {"00": 0.5, "11": 0.5}
    interleaved = []
    for n in plan["chain_lengths"]:
        qc = QuantumCircuit(n, 2)
        qc.h(0)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        qc.barrier(); qc.measure(0, 0); qc.measure(n - 1, 1)
        layout = qubits[:n]
        pm_orig = generate_preset_pass_manager(target=backend.target, optimization_level=3,
                                               initial_layout=layout)
        pm_upd = generate_preset_pass_manager(target=target, optimization_level=3,
                                              initial_layout=layout)
        interleaved.append(pm_orig.run(qc))
        interleaved.append(pm_upd.run(qc))

    all_orig, all_upd = [], []
    for trial in range(args.n_trials):
        t0 = datetime.now(timezone.utc)
        job = sampler.run(interleaved, shots=args.shots)
        res = job.result()
        log(dict(time=t0.isoformat(), backend=backend.name, kind="bell_trial", trial=trial,
                 qubits=qubits, n_circuits=len(interleaved), shots=args.shots,
                 job_id=job.job_id()))
        orig, upd = [], []
        for i in range(len(plan["chain_lengths"])):
            orig.append(hellinger_fidelity(ideal_dist, res[2 * i].data.c.get_counts()))
            upd.append(hellinger_fidelity(ideal_dist, res[2 * i + 1].data.c.get_counts()))
        all_orig.append(orig); all_upd.append(upd)
        print(f"  trial {trial}: job {job.job_id()}  original={orig}  updated={upd}")

    print("\nMean Hellinger fidelity per chain length:")
    for n, o, u in zip(plan["chain_lengths"], np.mean(all_orig, axis=0), np.mean(all_upd, axis=0)):
        print(f"  length {n:3d}: original {o:.3f}  updated {u:.3f}  "
              f"(updated - original {u - o:+.3f})")


if __name__ == "__main__":
    main()
