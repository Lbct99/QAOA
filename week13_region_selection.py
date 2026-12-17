"""
week13_region_selection.py -- does choosing qubits by MEASUREMENT beat choosing them by the backend's REPORTED calibration?

Week 12 could not answer that: it measured only the six qubits you gave it and kept the layout fixed, so the "updated"
and the "original" calibration compiled to the same circuit (a null test). This script fixes both problems:

  1. It characterizes a whole REGION (default 30 qubits around your pinned set) in parallel. Parallel experiments cost
     the same number of circuits whatever the number of qubits, so this is cheap: T1, T2, readout, 1Q randomized
     benchmarking and, new, 2Q randomized benchmarking on every coupler (the dominant error source).
  2. It saves measured AND reported numbers side by side, so the reported calibration is checked directly (rank
     correlation per quantity).
  3. It enumerates every connected 6-qubit set in the region, scores each from the reported errors and from the measured
     errors (surrogate first, then a real compile of the best candidates with the benchmark circuit), and picks the best
     set under each view.
  4. It writes the commands for a same-session A/B on the hardware: pinned set (your current one) against the best
     measured set, the best reported set and a random control, run with week11_backend_benchmark.py (--layout, --note).
     `week11_backend_benchmark.py --retrieve` then reports the A/B.

Usage (PowerShell, from C:\\Users\\loure\\QAOA):
    python week13_region_selection.py --backend ibm_fez                       plan only: region, circuit count, QPU estimate
    python week13_region_selection.py --backend ibm_fez --submit              characterize (asks you to type RUN)
    python week13_region_selection.py --backend ibm_fez --from-characterization week13_char_ibm_fez_<stamp>.json
                                                                              re-run the selection for free (no QPU time)

QPU time: the plan prints a rough estimate (0.75 ms per shot, from your own 3 s per 4096-shot job). Check the real
usage on the jobs page afterwards. --max-qpu-seconds refuses a plan above the limit.
Selection is done on a dry (metadata-only) service call: it uses no QPU time.
"""
import argparse
import copy
import itertools
import json
import os
import warnings
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings("ignore", message=".*Leaving `dataframe`.*", category=DeprecationWarning)

RUN_LOG = "week13_runs.jsonl"
MS_PER_SHOT = 0.75e-3          # seconds of QPU time per shot, from "3 s per 4096-shot job"


def log(entry):
    with open(RUN_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ----------------------------------------------------------------------------------------- graph helpers
def adjacency(backend):
    g = backend.coupling_map.graph.to_undirected(multigraph=False)
    adj = {int(q): set() for q in g.node_indices()}
    for a, b in g.edge_list():
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    return adj


def region_from_anchor(adj, anchor, size):
    """Multi-source BFS from the anchor qubits until `size` qubits: the anchor set is always inside the region."""
    region = list(dict.fromkeys(anchor))
    seen = set(region)
    frontier = list(region)
    while len(region) < size and frontier:
        nxt = []
        for q in frontier:
            for nb in sorted(adj[q]):
                if nb not in seen and len(region) < size:
                    seen.add(nb)
                    region.append(nb)
                    nxt.append(nb)
        frontier = nxt
    return sorted(region)


def edges_in(adj, qubits):
    qs = set(qubits)
    return sorted({tuple(sorted((a, b))) for a in qs for b in adj[a] if b in qs})


def connected_subsets(adj, region, k):
    """All connected induced subsets of `region` with k qubits (grown level by level, de-duplicated)."""
    rs = set(region)
    level = {frozenset([v]) for v in region}
    for _ in range(k - 1):
        new = set()
        for s in level:
            nb = set().union(*(adj[v] for v in s)) & rs - s
            for u in nb:
                new.add(s | {u})
        level = new
    return sorted(level, key=lambda s: sorted(s))


def disjoint_layers(edges):
    layers = []
    for e in edges:
        for layer in layers:
            if all(set(e).isdisjoint(x) for x in layer):
                layer.append(e)
                break
        else:
            layers.append([e])
    return layers


# ----------------------------------------------------------------------------------------- plan
def plan_counts(region, edges, args):
    n_layers = len(disjoint_layers(edges))
    c = dict(T1=len(args.t1_delays), T2=len(args.t1_delays), readout=2,
             rb1=len(args.rb1_lengths) * args.rb1_samples,
             rb2=0 if args.no_2q_rb else n_layers * len(args.rb2_lengths) * args.rb2_samples)
    c["total"] = sum(c.values())
    c["layers"] = n_layers
    c["qpu_s"] = c["total"] * args.shots * MS_PER_SHOT
    return c


# ----------------------------------------------------------------------------------------- reported (published) numbers
def _err(target, name, qargs):
    try:
        p = target[name][tuple(qargs)]
        return None if p is None or p.error is None else float(p.error)
    except Exception:
        return None


def published_snapshot(backend, qubits, edges):
    t = backend.target
    snap = dict(sx={}, x={}, readout={}, t1={}, t2={}, cz=[])
    for q in qubits:
        snap["sx"][str(q)] = _err(t, "sx", (q,))
        snap["x"][str(q)] = _err(t, "x", (q,))
        snap["readout"][str(q)] = _err(t, "measure", (q,))
        try:
            qp = t.qubit_properties[q]
            snap["t1"][str(q)] = float(qp.t1) if qp.t1 else None
            snap["t2"][str(q)] = float(qp.t2) if qp.t2 else None
        except Exception:
            snap["t1"][str(q)] = snap["t2"][str(q)] = None
    for a, b in edges:
        e = _err(t, "cz", (a, b))
        if e is None:
            e = _err(t, "cz", (b, a))
        snap["cz"].append([[a, b], e])
    return snap


# ----------------------------------------------------------------------------------------- characterization (the QPU part)
def _val(r):
    v = r.value
    nominal = float(getattr(v, "nominal_value", v))
    sd = getattr(v, "std_dev", None)
    return nominal, (float(sd) if sd is not None else float("nan"))


def _as_list(res):
    return list(res) if isinstance(res, (list, tuple)) else [res]


def extract(data, qubits, with_2q):
    import numpy as np_
    ch = dict(epg_sx={}, epg_x={}, t1={}, t2={}, readout={}, epg_cz=[])
    for key, name in (("epg_sx", "EPG_sx"), ("epg_x", "EPG_x"), ("t1", "T1"), ("t2", "T2")):
        for r in _as_list(data.analysis_results(name)):
            v, sd = _val(r)
            ch[key][str(r.device_components[0].index)] = dict(v=v, sd=sd)
    mitigator = _as_list(data.analysis_results("Local Readout Mitigator"))[0].value
    for q in qubits:
        ch["readout"][str(q)] = np_.asarray(mitigator.assignment_matrix(q)).tolist()
    if with_2q:
        try:
            for r in _as_list(data.analysis_results("EPG_cz")):
                v, sd = _val(r)
                ch["epg_cz"].append(dict(q=[c.index for c in r.device_components], v=v, sd=sd))
        except Exception as ex:                      # a failed 2Q fit must not lose the 1Q/T1/readout numbers
            print(f"  note: no usable 2Q EPG results ({type(ex).__name__}); the selection falls back to reported 2Q errors")
    return ch


def characterize_region(exp_backend, run_kwargs, qubits, edges, args, backend_name):
    from qiskit_experiments.library import T1, T2Hahn, LocalReadoutError, StandardRB
    from qiskit_experiments.framework import BatchExperiment, ParallelExperiment
    batches = [
        ParallelExperiment([T1(physical_qubits=[q], delays=args.t1_delays) for q in qubits], exp_backend, analysis=None),
        ParallelExperiment([T2Hahn(physical_qubits=[q], delays=args.t1_delays) for q in qubits], exp_backend, analysis=None),
        LocalReadoutError(qubits),
        ParallelExperiment([StandardRB(physical_qubits=[q], lengths=args.rb1_lengths, num_samples=args.rb1_samples)
                            for q in qubits], exp_backend, analysis=None),
    ]
    if not args.no_2q_rb:
        for layer in disjoint_layers(edges):
            batches.append(ParallelExperiment(
                [StandardRB(physical_qubits=list(e), lengths=args.rb2_lengths, num_samples=args.rb2_samples)
                 for e in layer], exp_backend, analysis=None))
    exp = BatchExperiment(batches, exp_backend, flatten_results=True, analysis=None)
    t0 = datetime.now(timezone.utc)
    data = exp.run(**run_kwargs).block_for_results()
    job_ids = list(data.job_ids)
    print(f"\nCharacterization done ({t0.isoformat()}); job id(s): {job_ids}")
    return extract(data, qubits, not args.no_2q_rb), job_ids, t0


def save_characterization(path, backend_name, qubits, edges, ch, published, args, job_ids, when):
    with open(path, "w") as f:
        json.dump(dict(backend=backend_name, time=when.isoformat(), qubits=list(qubits), edges=[list(e) for e in edges],
                       job_ids=job_ids, shots=args.shots, rb1_lengths=list(args.rb1_lengths), rb1_samples=args.rb1_samples,
                       rb2_lengths=list(args.rb2_lengths), rb2_samples=args.rb2_samples, t1_delays=list(args.t1_delays),
                       measured=ch, published=published), f, indent=1)


# ----------------------------------------------------------------------------------------- measured versus reported
def _valid_epg(v, sd=None, sd_known=True):
    """A measured error is used only if it is plausible and, when error bars exist, not swamped by them
    (relative uncertainty below 50%); otherwise the selection falls back to the reported value."""
    if v is None or not np.isfinite(v) or not (1e-5 < v < 0.1):
        return False
    if sd_known:
        return sd is not None and np.isfinite(sd) and sd < 0.5 * v
    return True


def _sd_known(items):
    return any(np.isfinite(d["sd"]) for d in items)


def flat_errors(ch, published):
    """Per-quantity dictionaries for the REPORTED view and the MEASURED view (measured falls back to reported when a
    fit failed or is implausible)."""
    rep = dict(sx={int(q): v for q, v in published["sx"].items()}, x={int(q): v for q, v in published["x"].items()},
               ro={int(q): v for q, v in published["readout"].items()},
               cz={tuple(sorted(e)): v for e, v in published["cz"]})
    mea = copy.deepcopy(rep)
    flags = dict(sx=0, x=0, ro=0, cz=0, n_sx=0, n_x=0, n_ro=0, n_cz=0)
    k_sx, k_x, k_cz = _sd_known(ch["epg_sx"].values()), _sd_known(ch["epg_x"].values()), _sd_known(ch["epg_cz"])
    for q, d in ch["epg_sx"].items():
        flags["n_sx"] += 1
        if _valid_epg(d["v"], d["sd"], k_sx):
            mea["sx"][int(q)] = d["v"]
        else:
            flags["sx"] += 1
    for q, d in ch["epg_x"].items():
        flags["n_x"] += 1
        if _valid_epg(d["v"], d["sd"], k_x):
            mea["x"][int(q)] = d["v"]
        else:
            flags["x"] += 1
    for q, m in ch["readout"].items():
        flags["n_ro"] += 1
        m = np.asarray(m)
        e = float((m[0, 1] + m[1, 0]) / 2)
        if 0.0 <= e < 0.5:
            mea["ro"][int(q)] = e
        else:
            flags["ro"] += 1
    for d in ch["epg_cz"]:
        flags["n_cz"] += 1
        if _valid_epg(d["v"], d["sd"], k_cz):
            mea["cz"][tuple(sorted(d["q"]))] = d["v"]
        else:
            flags["cz"] += 1
    return rep, mea, flags


def agreement_report(ch, published):
    from scipy.stats import spearmanr
    print("\nMeasured against reported, over the whole region (Spearman rank correlation; median measured/reported):")
    pairs = {
        "1Q error (sx)": [(d["v"], published["sx"].get(q)) for q, d in ch["epg_sx"].items()],
        "readout error": [((np.asarray(m)[0, 1] + np.asarray(m)[1, 0]) / 2, published["readout"].get(q)) for q, m in ch["readout"].items()],
        "2Q error (cz)": [(d["v"], dict((tuple(sorted(e)), v) for e, v in published["cz"]).get(tuple(sorted(d["q"])))) for d in ch["epg_cz"]],
        "T1": [(d["v"], published["t1"].get(q)) for q, d in ch["t1"].items()],
        "T2": [(d["v"], published["t2"].get(q)) for q, d in ch["t2"].items()],
    }
    for name, pr in pairs.items():
        pr = [(m, r) for m, r in pr if m is not None and r is not None and np.isfinite(m) and np.isfinite(r) and r > 0 and m > 0]
        if len(pr) < 4:
            print(f"  {name:15s} too few valid pairs ({len(pr)})")
            continue
        m, r = np.array(pr).T
        rho = spearmanr(m, r)
        print(f"  {name:15s} n = {len(pr):3d}   rho = {rho[0]:+.2f}   median measured/reported = {np.median(m / r):.2f}")
    print("  A high rho means the reported numbers rank the qubits like the measurement does; a median far from 1 means a")
    print("  systematic offset (RB at these lengths and shots is also coarser than the daily calibration).")


# ----------------------------------------------------------------------------------------- scoring
def surrogate(S, adj, err, g2=107.0, n_sx=206.0):
    """Predicted fidelity of a set from its induced couplers, 1Q and readout errors: the 2Q gates are assumed to spread
    evenly over the (tree-shaped) set's couplers. Cheap; used to shortlist candidates before the real compile."""
    es = edges_in(adj, S)
    if not es:
        return 0.0
    f = 1.0
    for e in es:
        f *= (1.0 - (err["cz"].get(e) if err["cz"].get(e) is not None else 0.01)) ** (g2 / len(es))
    for q in S:
        f *= (1.0 - (err["sx"].get(q) if err["sx"].get(q) is not None else 5e-4)) ** (n_sx / len(S))
        f *= 1.0 - (err["ro"].get(q) if err["ro"].get(q) is not None else 0.02)
    return f


def build_target(backend, err):
    from qiskit.transpiler import InstructionProperties
    t = copy.deepcopy(backend.target)

    def setp(name, qargs, e):
        if e is None:
            return
        try:
            old = t[name][tuple(qargs)]
        except KeyError:
            return
        t.update_instruction_properties(name, tuple(qargs), InstructionProperties(duration=old.duration if old else None, error=e))

    for q, e in err["sx"].items():
        setp("sx", (q,), e)
    for q, e in err["x"].items():
        setp("x", (q,), e)
    for q, e in err["ro"].items():
        setp("measure", (q,), e)
    for (a, b), e in err["cz"].items():
        try:
            t["cz"][(a, b)]
            setp("cz", (a, b), e)
        except KeyError:
            setp("cz", (b, a), e)
    return t


def build_benchmark_circuit(data_path):
    """The same rule circuit week11_backend_benchmark.py submits."""
    from qiskit.circuit.library import QAOAAnsatz
    from qaoa_instance_generator import QAOASim
    from week10_depth_experiment import rule_params
    from week3_qaoa_circuit import cost_hamiltonian
    d = np.load(data_path)
    h, J = d["h"], d["J"]
    n = len(h)
    sim = QAOASim(h, J, 2)
    params, _ = rule_params(sim, float(np.sqrt(np.sum(h ** 2) + np.sum(J ** 2))))
    ansatz = QAOAAnsatz(cost_operator=cost_hamiltonian(h, J, n), reps=2)
    binding = {}
    for q in ansatz.parameters:
        k = int("".join(c for c in q.name if c.isdigit()))
        binding[q] = params[k] if ("\u03b3" in q.name or "gamma" in q.name.lower()) else params[2 + k]
    qc = ansatz.decompose(reps=2).assign_parameters(binding)
    qc.measure_all()
    return qc, n


def compile_set(qc, backend, S):
    """Fix the qubit SET, search the best ordering (same routine as week11/week5), compile at level 3."""
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager as gpm
    from week11_backend_benchmark import search_layout
    layout, info = search_layout(qc, backend, sorted(S), gpm)
    t = gpm(optimization_level=3, backend=backend, seed_transpiler=42, initial_layout=layout).run(qc)
    return t, layout, info


def predicted(t, target):
    from week11_backend_benchmark import predict_fidelity
    return predict_fidelity(t, SimpleNamespace(target=target))


def select(backend, qc, adj, region, k, rep, mea, anchor, topk, controls, seed=7):
    """Returns the table of evaluated sets and the chosen ones."""
    cands = connected_subsets(adj, region, k)
    print(f"\n{len(cands)} connected {k}-qubit sets in the region. Shortlisting by surrogate score, then compiling.")
    sur_rep = sorted(cands, key=lambda S: -surrogate(S, adj, rep))
    sur_mea = sorted(cands, key=lambda S: -surrogate(S, adj, mea))
    shortlist = []
    for S in sur_rep[:topk] + sur_mea[:topk] + [frozenset(anchor)]:
        if S not in shortlist:
            shortlist.append(S)
    rng = np.random.default_rng(seed)
    pool = [S for S in cands if S not in shortlist]
    ctrl = [pool[i] for i in rng.permutation(len(pool))[:controls]] if pool else []
    shortlist += [S for S in ctrl if S not in shortlist]
    t_rep, t_mea = build_target(backend, rep), build_target(backend, mea)
    rows = []
    for i, S in enumerate(shortlist, 1):
        t, layout, info = compile_set(qc, backend, S)
        pr, pm = predicted(t, t_rep), predicted(t, t_mea)
        rows.append(dict(qubits=sorted(S), layout=layout, info=info, twoq=sum(v for kk, v in t.count_ops().items() if kk in ("cz", "cx", "ecr")),
                         pred_reported=pr["pred_fid"], pred_measured=pm["pred_fid"], control=S in ctrl, anchor=S == frozenset(anchor)))
        print(f"  compiled {i}/{len(shortlist)}: {sorted(S)}  ({info})")
    best_rep = max(rows, key=lambda r: r["pred_reported"])
    best_mea = max(rows, key=lambda r: r["pred_measured"])
    return rows, best_rep, best_mea


def print_selection(rows, best_rep, best_mea):
    print(f"\n{'qubit set':34s} {'CZ':>4s} {'pred. (reported)':>17s} {'pred. (measured)':>17s}  role")
    for r in sorted(rows, key=lambda r: -r["pred_measured"]):
        role = []
        if r["anchor"]:
            role.append("pinned")
        if r is best_rep:
            role.append("best reported")
        if r is best_mea:
            role.append("best measured")
        if r["control"]:
            role.append("control")
        print(f"{str(r['qubits']):34s} {r['twoq']:4d} {r['pred_reported']:17.3f} {r['pred_measured']:17.3f}  {', '.join(role)}")
    if best_rep["qubits"] == best_mea["qubits"]:
        print("\nThe reported and the measured calibration pick the SAME set: nothing to compare between them.")


def ab_commands(backend_name, rows, best_rep, best_mea, data_path):
    sets = {}
    for label, r in (("pinned", next(r for r in rows if r["anchor"])), ("measured", best_mea), ("reported", best_rep)):
        key = tuple(r["qubits"])
        sets.setdefault(key, []).append(label)
    for r in rows:
        if r["control"] and tuple(r["qubits"]) not in sets:
            sets[tuple(r["qubits"])] = ["control"]
    cmds = []
    for qs, labels in sets.items():
        lab = "+".join(labels)
        cmds.append(f'python week11_backend_benchmark.py --data {data_path} --backends {backend_name} '
                    f'--layout {backend_name}={",".join(map(str, qs))} --note "ab:{lab}" --submit')
    return cmds


# ----------------------------------------------------------------------------------------- main
def default_anchor(backend_name):
    """The most recent qubit set the benchmark used on this backend (from week11_runs.jsonl)."""
    best = None
    try:
        with open("week11_runs.jsonl") as f:
            for line in f:
                e = json.loads(line)
                qs = (e.get("calib") or {}).get("physical_qubits")
                if e.get("backend") == backend_name and qs:
                    best = sorted(int(q) for q in qs)
    except FileNotFoundError:
        pass
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--data", default="hw6_pipeline.npz")
    ap.add_argument("--anchor", type=int, nargs="+", help="the pinned set the region is built around "
                                                          "(default: the last set week11 used on this backend)")
    ap.add_argument("--region-size", type=int, default=30)
    ap.add_argument("--shots", type=int, default=500)
    ap.add_argument("--t1-delays", type=float, nargs="+", default=[1e-6, 60e-6, 250e-6])
    ap.add_argument("--rb1-lengths", type=int, nargs="+", default=[10, 50, 100, 200, 300],
                    help="1Q RB lengths (an RB fit has 3 parameters: fewer than 5 lengths give huge error bars)")
    ap.add_argument("--rb1-samples", type=int, default=4)
    ap.add_argument("--rb2-lengths", type=int, nargs="+", default=[2, 6, 12, 25, 50], help="2Q RB lengths")
    ap.add_argument("--rb2-samples", type=int, default=4)
    ap.add_argument("--no-2q-rb", action="store_true", help="skip the 2Q randomized benchmarking (not recommended: 2Q errors dominate)")
    ap.add_argument("--topk", type=int, default=3, help="sets shortlisted per view before the real compile")
    ap.add_argument("--controls", type=int, default=1, help="random control sets for the A/B")
    ap.add_argument("--max-qpu-seconds", type=float, default=120.0)
    ap.add_argument("--from-characterization", metavar="FILE")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()

    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    backend = service.backend(args.backend)
    run_selection(backend, service, args)


def run_selection(backend, service, args):
    """Everything after the backend object exists (importable, so it can be tested offline)."""
    qc, n = build_benchmark_circuit(args.data)
    adj = adjacency(backend)
    saved = None
    if args.from_characterization:
        with open(args.from_characterization) as f:
            saved = json.load(f)
        if saved["backend"] != args.backend:
            raise SystemExit(f"{args.from_characterization} was measured on {saved['backend']}, not {args.backend}.")
        region, edges = saved["qubits"], [tuple(e) for e in saved["edges"]]
        anchor = args.anchor or default_anchor(args.backend) or region[:n]
        print(f"Re-using the characterization of {saved['time']} ({len(region)} qubits).")
    else:
        anchor = args.anchor or default_anchor(args.backend)
        if not anchor:
            raise SystemExit("No anchor set known for this backend: pass --anchor Q1 .. Q6 (e.g. the set from week11).")
        if len(anchor) != n:
            raise SystemExit(f"--anchor needs {n} qubits.")
        region = region_from_anchor(adj, anchor, args.region_size)
        edges = edges_in(adj, region)
    print(f"Backend {backend.name}: anchor (pinned) set {sorted(anchor)}, region of {len(region)} qubits with {len(edges)} couplers.")

    if saved is None:
        c = plan_counts(region, edges, args)
        print(f"\nPlan: {c['total']} circuits ({c['T1']} T1, {c['T2']} T2, {c['readout']} readout, {c['rb1']} 1Q-RB, "
              f"{c['rb2']} 2Q-RB in {c['layers']} coupler layers), {args.shots} shots each.")
        print(f"Rough QPU time: {c['qpu_s']:.0f} s (0.75 ms per shot; the real value can be 50% off). Check the jobs page afterwards.")
        if c["qpu_s"] > args.max_qpu_seconds:
            raise SystemExit(f"Estimate above --max-qpu-seconds ({args.max_qpu_seconds:.0f}). Reduce --shots, --rb2-samples or --region-size, or raise the limit deliberately.")
        if not args.submit:
            print("\nPlan only (nothing was sent). Add --submit to run the characterization.")
            return
        if input("\nType RUN to submit this to real hardware, anything else to cancel: ").strip() != "RUN":
            raise SystemExit("Cancelled.")
        from qiskit_ibm_runtime import SamplerV2
        sampler = SamplerV2(mode=backend)
        sampler.options.environment.job_tags = ["week13_region_selection"]
        published = published_snapshot(backend, region, edges)        # the reported numbers AT THIS MOMENT
        ch, job_ids, when = characterize_region(backend, dict(sampler=sampler, shots=args.shots), region, edges, args, args.backend)
        path = f"week13_char_{args.backend}_{when.strftime('%Y%m%dT%H%M%SZ')}.json"
        save_characterization(path, args.backend, region, edges, ch, published, args, job_ids, when)
        log(dict(time=when.isoformat(), backend=args.backend, kind="region_characterization", region=region, job_ids=job_ids, file=path))
        print(f"Saved the measured and reported numbers to {path} (re-use with --from-characterization).")
        for jid in job_ids:                                         # best effort: the real QPU time
            try:
                print(f"  job {jid}: {service.job(jid).usage()} s of QPU time")
            except Exception:
                pass
    else:
        ch, published = saved["measured"], saved["published"]

    agreement_report(ch, published)
    rep, mea, flags = flat_errors(ch, published)
    print(f"\nMeasured values that fell back to the reported value (failed, implausible or error bar above 50%): sx {flags['sx']}/{flags['n_sx']}, "
          f"x {flags['x']}/{flags['n_x']}, readout {flags['ro']}/{flags['n_ro']}, cz {flags['cz']}/{flags['n_cz']}")
    rows, best_rep, best_mea = select(backend, qc, adj, region, n, rep, mea, anchor, args.topk, args.controls)
    print_selection(rows, best_rep, best_mea)
    cmds = ab_commands(args.backend, rows, best_rep, best_mea, args.data)
    ps1 = f"week13_ab_{args.backend}.ps1"
    with open(ps1, "w") as f:
        f.write("\n".join(cmds) + "\n")
    print(f"\nSame-session A/B on the hardware ({len(cmds)} jobs of about 3 s each). Run these back to back (written to {ps1}):")
    for c in cmds:
        print("  " + c)
    print("\nThen: python week11_backend_benchmark.py --data hw6_pipeline.npz --retrieve   (section: measured against reported selection)")
    print("Read it as: one session is an indication (shot noise is about 0.013 per retention); repeat on another day.")


if __name__ == "__main__":
    main()
