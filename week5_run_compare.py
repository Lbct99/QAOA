"""
week5_run_compare.py -- analyse and compare week5 hardware runs (hw6_hardware_result*.npz), at no quantum cost.

For every file it reports, with the same definitions as the week 11 tables:
  * energy retention  (measured energy / noiseless energy), P(optimal), P(feasible), each +- shot noise
  * how far the whole measured distribution is from the noiseless one (total variation distance) and what that
    distance would be from shot noise alone
  * a per-state table: noiseless probability against what each run measured (z-score vs the noiseless value)
With two or more files it also compares consecutive runs (by job time): difference +- shot noise, z-score.

Usage (PowerShell, from C:\\Users\\loure\\QAOA):
    python week5_run_compare.py runs\\hw6_hardware_result_dc40hquq4uuc73a7q9hg.npz hw6_hardware_result.npz
    python week5_run_compare.py hw6_hardware_result.npz                 (one file: no pairwise part)
    python week5_run_compare.py runs\\ibm_kingston_dc40hquq4uuc73a7q9hg.json runs\\ibm_kingston_dc8kneku51gc73d3epe0.json
                                                                        (the json records hold counts AND qubits)
    python week5_run_compare.py --fetch dc40hquq4uuc73a7q9hg            (UNTESTED: pulls a job's counts from IBM
                                                                         and saves them under runs\\ first)

The noiseless reference is the week 11 reference (p=2 start-rule parameters). The week 5 script optimises its own
parameters; they reach the same energy (-0.1477) but the week 6 table gave P(feasible) 0.575 against 0.569 here, so
small differences in the ideal P(feasible) and P(optimal) of about 1% are expected and do not matter for large effects.
Shot noise is only one source of scatter: the z-scores against the noiseless distribution measure hardware noise,
and the run-to-run z-scores measure how much two runs differ beyond what 4096 shots alone would give.
"""
import argparse
import json
import os
import warnings
from datetime import datetime

import numpy as np

warnings.filterwarnings("ignore")

from qaoa_instance_generator import QAOASim
from week10_depth_experiment import rule_params, numpy_probs, count_stats

try:
    from week11_backend_benchmark import job_id_time
except Exception:  # the run time is only a label
    def job_id_time(job_id):
        return None


def load_run(path):
    """A run file: runs/hw6_hardware_result_<job>.npz / hw6_hardware_result.npz, or runs/<backend>_<job>.json
    (every week5_hardware_run.py run since 28 October wrote such a json with the raw counts and the measured qubits)."""
    qubits = layout = None
    if path.lower().endswith(".json"):
        with open(path) as f:
            rec = json.load(f)
        jid, backend = str(rec.get("job_id", "unknown")), str(rec.get("backend", "unknown"))
        counts, qubits, layout = rec["raw_counts"], rec.get("measured_qubits"), rec.get("initial_layout")
        t = job_id_time(jid)
        if t is None and rec.get("submitted_utc"):
            t = datetime.fromisoformat(rec["submitted_utc"]).astimezone()
    else:
        hw = np.load(path, allow_pickle=True)
        jid = str(hw["job_id"]) if "job_id" in hw.files else "unknown"
        backend = str(hw["backend"]) if "backend" in hw.files else "unknown"
        counts = hw["raw_counts"].item()
        t = job_id_time(jid)
    return dict(path=path, job_id=jid, backend=backend, counts=counts, time=t, qubits=qubits, layout=layout,
                label=f"{backend.replace('ibm_', '')} {t.strftime('%m-%d %H:%M') if t else os.path.basename(path)}")


def fetch_run(job_id, out_dir="runs"):
    """Pull a finished job's counts from IBM and store them in the same format week5_hardware_run.py uses."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    job = QiskitRuntimeService().job(job_id)
    status = str(job.status())
    if "DONE" not in status.upper():
        raise SystemExit(f"Job {job_id} is {status}, not DONE.")
    data = job.result()[0].data
    counts = {str(k): int(v) for k, v in next(iter(data.values())).get_counts().items()}
    b = job.backend()
    backend = getattr(b, "name", str(b))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"hw6_hardware_result_{job_id}.npz")
    np.savez(path, job_id=job_id, backend=backend, raw_counts=np.array(counts, dtype=object))
    print(f"Fetched {job_id} ({backend}, {sum(counts.values())} shots) -> {path}")
    return path


def probs_from(counts, dim):
    p = np.zeros(dim)
    total = float(sum(counts.values()))
    for b, c in counts.items():
        p[int(str(b).replace(" ", ""), 2)] += c / total
    return p, int(total)


def tvd(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def floor_one(p, n, rng, reps=2000):
    """Mean total variation distance between a sample of n shots and the true distribution."""
    return float(np.mean([tvd(rng.multinomial(n, p) / n, p) for _ in range(reps)]))


def floor_two(p, n1, n2, rng, reps=2000):
    return float(np.mean([tvd(rng.multinomial(n1, p) / n1, rng.multinomial(n2, p) / n2) for _ in range(reps)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="hw6_hardware_result*.npz or runs/<backend>_<job>.json files "
                                             "(default: hw6_hardware_result.npz)")
    ap.add_argument("--data", default="hw6_pipeline.npz")
    ap.add_argument("--fetch", nargs="+", metavar="JOB_ID", help="fetch these job IDs from IBM first (untested)")
    ap.add_argument("--top", type=int, default=6, help="noiseless top states shown in the state table")
    args = ap.parse_args()

    files = list(args.files)
    for jid in (args.fetch or []):
        files.append(fetch_run(jid))
    if not files:
        files = ["hw6_hardware_result.npz"]

    d = np.load(args.data)
    h, J = d["h"], d["J"]
    n, budget = len(h), int(d["budget"])
    tick = [str(t) for t in d["tickers"]] if "tickers" in d.files else [f"q{i}" for i in range(n)]
    best_x = np.array(d["best_x"], dtype=int)
    opt_idx = int(sum(int(best_x[i]) << i for i in range(n)))
    feasible = np.array([bin(k).count("1") == budget for k in range(2 ** n)])
    scale = float(np.sqrt(np.sum(h ** 2) + np.sum(J ** 2)))
    sim = QAOASim(h, J, 2)
    diag = sim.diag
    params, _ = rule_params(sim, scale)
    pr = numpy_probs(sim, params)
    ideal_E, ideal_Po, ideal_Pf = float(pr @ diag), float(pr[opt_idx]), float(pr[feasible].sum())
    print(f"Instance: budget {budget}; noiseless reference: energy {ideal_E:.4f}, P(optimal) {ideal_Po:.3f}, "
          f"P(feasible) {ideal_Pf:.3f}")

    runs = [load_run(f) for f in files]
    runs.sort(key=lambda r: r["time"].timestamp() if r["time"] else 0.0)
    rng = np.random.default_rng(0)
    for r in runs:
        r["p"], r["N"] = probs_from(r["counts"], 2 ** n)
        r["s"] = count_stats(r["counts"], diag, opt_idx, feasible)
        r["tvd"] = tvd(r["p"], pr)
        r["floor"] = floor_one(pr, r["N"], rng)

    print(f"\n{'run':22s} {'job':22s} {'shots':>6s} {'E (+- SE)':>18s} {'retention':>10s} "
          f"{'P(opt)':>14s} {'P(feas)':>14s} {'TVD vs ideal':>13s}")
    for r in runs:
        s = r["s"]
        print(f"{r['label']:22s} {r['job_id']:22s} {r['N']:6d} {s['E']:9.4f} +- {s['seE']:.4f} "
              f"{s['E'] / ideal_E:10.2f} {s['Popt']:7.3f} +- {s['sePopt']:.3f} {s['Pfeas']:7.3f} +- {s['sePfeas']:.3f} "
              f"{r['tvd']:8.3f} (shot-noise floor {r['floor']:.3f})")

    for r in runs:
        if r.get("qubits"):
            print(f"  {r['label']}: measured qubits {r['qubits']}" + (f", initial layout {r['layout']}" if r.get("layout") else ""))

    # ---- per-state table ----
    chosen = set(int(k) for k in np.argsort(-pr)[:args.top])
    for r in runs:
        chosen |= set(int(k) for k in np.argsort(-r["p"])[:4])
    chosen = sorted(chosen, key=lambda k: -pr[k])

    def name(k):
        return "+".join(tick[i] for i in range(n) if (k >> i) & 1) or "-"

    print("\nPer state: noiseless probability, then measured (z-score against the noiseless value, shot noise only).")
    head = f"{'state':8s} {'selected':16s} {'feas':>4s} {'ideal':>6s}"
    for r in runs:
        head += f" | {r['label']:>20s}"
    print(head)
    for k in chosen:
        p = pr[k]
        line = f"{format(k, f'0{n}b'):8s} {name(k):16s} {'yes' if feasible[k] else 'no':>4s} {p * 100:5.1f}%"
        for r in runs:
            se = np.sqrt(p * (1 - p) / r["N"])
            z = (r["p"][k] - p) / se if se > 0 else float("nan")
            line += f" | {r['p'][k] * 100:8.1f}% ({z:+6.1f})"
        mark = "  <- optimum" if k == opt_idx else ""
        print(line + mark)

    # ---- pairwise comparison ----
    if len(runs) >= 2:
        print("\nConsecutive runs (second minus first; SE from shot noise only):")
        for a, b in zip(runs[:-1], runs[1:]):
            print(f"  {a['label']}  ->  {b['label']}")
            for nm, ka, kb, sa, sb, scl in (
                    ("retention", a["s"]["E"], b["s"]["E"], a["s"]["seE"], b["s"]["seE"], abs(ideal_E)),
                    ("P(optimal)", a["s"]["Popt"], b["s"]["Popt"], a["s"]["sePopt"], b["s"]["sePopt"], 1.0),
                    ("P(feasible)", a["s"]["Pfeas"], b["s"]["Pfeas"], a["s"]["sePfeas"], b["s"]["sePfeas"], 1.0)):
                if nm == "retention":
                    ka, kb = ka / ideal_E, kb / ideal_E
                    sa, sb = sa / scl, sb / scl
                se = float(np.hypot(sa, sb))
                print(f"    {nm:12s} {kb - ka:+.3f} +- {se:.3f}  (z {((kb - ka) / se if se > 0 else float('nan')):+.1f})")
            print(f"    distance between the two measured distributions (TVD) {tvd(a['p'], b['p']):.3f}; "
                  f"shot noise alone would give about {floor_two(pr, a['N'], b['N'], rng):.3f}")

    print("\nReading guide: retention near 1 means the energy is close to noiseless; a TVD far above its shot-noise floor"
          "\nis hardware noise. Run-to-run z-scores far above about 3 mean the runs differ by more than shot noise,"
          "\nbut with a different device or day the cause (device, calibration, compiled layout) cannot be separated"
          "\nfrom two runs. A state that sits at +20 or more against the noiseless value in every run points to a"
          "\nsystematic effect of noise or of the circuit, not to chance.")


if __name__ == "__main__":
    main()
