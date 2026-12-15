import csv
import inspect
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from time import monotonic, sleep

import numpy as np
import scipy
from scipy.optimize._differentialevolution import DifferentialEvolutionSolver
from tqdm import tqdm

from config import (A4_BRDD_CAP, A4_COOLDOWN_SECONDS, A4_MA_CAP, A4_REALIZATIONS, A4_RESULTS, A4_TOPOLOGY, WORKERS,
                    DELAY_MEAN_SCALE, MA_BATCH_SIZE, MA_REVISION, MUTATION, POPSIZE, RECOMBINATION, SEARCH_BOUNDS,
                    SEED, TARGET)
from data_io import make_dir
from delay import active_reports, delay_parameters, inject_reporting_delay, ma_candidate, ma_kernels
from metrics import reconstruction_fidelity
from networks import build_parameters
from reconstruction import delay_fit_objective
from simulation import generate_ground_truth

METHODS = ("brdd", "ma")
INCLUSION_RULE = (f"OBJ > {TARGET} at the generating delays and positive reported active cases "
                  f"at the peak of reported recoveries plus deaths")
SUMMARY_COLUMNS = ("brdd_solve_s", "ma_solve_s", "brdd_OBJ", "ma_OBJ", "brdd_NRMSE", "ma_NRMSE", "delayed_NRMSE",
                   "brdd_minus_ma_solve_s", "brdd_minus_ma_OBJ", "brdd_minus_ma_NRMSE")

MA_START = None
MA_ARRIVED = None
MA_WORKERS = None


def configuration():
    return {
        "seed": SEED,
        "realizations": A4_REALIZATIONS,
        "objective": ("Both methods correlate active cases on day t with recoveries and deaths on day t+1, "
                      "and recoveries with deaths on the same day."),
        "inclusion_rule": INCLUSION_RULE,
        "brdd_workers": WORKERS,
        "ma_workers": min(A4_REALIZATIONS, WORKERS),
        "brdd_cap_per_dataset": A4_BRDD_CAP,
        "ma_cap": A4_MA_CAP,
        "pairing_rule": "Replace the dataset if B-RDD finds no admissible candidate.",
        "target": TARGET,
        "cooldown_s": A4_COOLDOWN_SECONDS,
        "brdd": f"rand1bin, deferred, Latin hypercube, F={MUTATION}, CR={RECOMBINATION}, no polish",
        "brdd_popsize_multiplier": POPSIZE,
        "search_bounds": SEARCH_BOUNDS,
        "ma_revision": MA_REVISION,
        "ma_sampling": "Independent uniform p in [0,1), mean in [0,30), lambda=p*mean; D,I,R order",
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": sys.version,
    }


def generate_realization(index, replacements):
    if replacements == 0:
        key = (index,)
    else:
        key = (index, 3, replacements)
    children = np.random.SeedSequence(SEED, spawn_key=key).spawn(3)
    data_seed = int(children[0].generate_state(1)[0])
    brdd_seed = int(children[1].generate_state(1)[0])
    ma_seed = int(children[2].generate_state(1)[0])
    parameters = build_parameters(1, A4_TOPOLOGY, seed=data_seed)
    truth = generate_ground_truth(parameters)
    observations = inject_reporting_delay(parameters, truth, require_peak=True)
    return {
        "seed": data_seed,
        "brdd_seed": brdd_seed,
        "ma_seed": ma_seed,
        "generation_retries": int(parameters["delay_retries"].sum()),
        "observations": observations,
        "truth": truth,
    }


def new_search_result():
    return {"evaluations": 0, "generation": 0, "best": None, "params": None, "hit": None,
            "seconds": 0.0, "eligible": 0, "reconstruction": None}


def record_first_hit(state, score, seconds):
    if state["hit"] is None and score is not None and score >= TARGET:
        state["hit"] = (state["evaluations"], seconds)


def search_status(result):
    if result["hit"]:
        return "target reached"
    if result["reconstruction"] is None:
        return "failed: no admissible candidate"
    return "cap exhausted"


def evaluate_candidate(function, candidate):
    with np.errstate(all="ignore"):
        return function(candidate)


def evaluate_population(function, candidates, pool, state, started):
    jobs = {}
    for index in range(len(candidates)):
        jobs[pool.submit(evaluate_candidate, function, candidates[index])] = index
    energies = np.empty(len(jobs))
    for job in as_completed(jobs):
        energy = job.result()
        energies[jobs[job]] = energy
        state["evaluations"] += 1
        if np.isfinite(energy):
            state["eligible"] += 1
            if state["best"] is None or -energy > state["best"]:
                state["best"] = -float(energy)
                record_first_hit(state, state["best"], monotonic() - started)
    return energies


def run_brdd(data, pool):
    observations = data["observations"]
    state = new_search_result()
    started = monotonic()
    options = {
        "args": (observations["I"], observations["R"], observations["D"]),
        "strategy": "rand1bin",
        "popsize": POPSIZE,
        "mutation": MUTATION,
        "recombination": RECOMBINATION,
        "polish": False,
        "updating": "deferred",
        "workers": partial(evaluate_population, pool=pool, state=state, started=started),
        "maxfun": A4_BRDD_CAP,
    }
    rng = np.random.RandomState(data["brdd_seed"])
    if "rng" in inspect.signature(DifferentialEvolutionSolver).parameters:
        options["rng"] = rng
    else:
        options["seed"] = rng
    with DifferentialEvolutionSolver(delay_fit_objective, SEARCH_BOUNDS, **options) as solver:
        solver.population_energies = solver._calculate_population_energies(solver.population)
        solver._promote_lowest_energy()
        while state["hit"] is None and state["evaluations"] < A4_BRDD_CAP:
            if next(solver, None) is None:
                break
            state["generation"] += 1
        if state["best"] is not None:
            kernels = ma_kernels(solver.x, len(observations["I"]))
            reports = [observations["D"], observations["I"], observations["R"]]
            _, state["reconstruction"] = ma_candidate(kernels, reports)
            lam, p = delay_parameters(solver.x)
            state["params"] = np.r_[p, lam]
    state["seconds"] = monotonic() - started
    return state


def generate_and_fit(index, pool):
    rejected = []
    while True:
        data = generate_realization(index, len(rejected))
        result = run_brdd(data, pool)
        if result["reconstruction"] is not None:
            data["rejected"] = rejected
            result["status"] = search_status(result)
            return data, result
        rejected.append({"seed": data["seed"], "evaluations": result["evaluations"],
                         "seconds": result["seconds"], "delay_redraws": data["generation_retries"]})
        tqdm.write(f"Realization {index}: no admissible candidate, generating replacement {len(rejected)}")


def run_brdd_stage():
    realizations = []
    results = []
    cooldown = 0.0
    started = monotonic()
    with ProcessPoolExecutor(WORKERS, mp_context=mp.get_context("spawn")) as pool:
        for index in tqdm(range(1, A4_REALIZATIONS + 1), desc="B-RDD"):
            data, result = generate_and_fit(index, pool)
            realizations.append(data)
            results.append(result)
            if index < A4_REALIZATIONS:
                pause_started = monotonic()
                sleep(A4_COOLDOWN_SECONDS)
                cooldown += monotonic() - pause_started
    return realizations, results, monotonic() - started - cooldown


def start_ma_worker(start_event, arrived, workers):
    global MA_START, MA_ARRIVED, MA_WORKERS
    MA_START = start_event
    MA_ARRIVED = arrived
    MA_WORKERS = workers
    np.seterr(all="ignore")


def run_ma(observations, ma_seed):
    with MA_ARRIVED.get_lock():
        MA_ARRIVED.value += 1
        if MA_ARRIVED.value == MA_WORKERS:
            MA_START.set()
    MA_START.wait()
    reports = [observations["D"].ravel(), observations["I"].ravel(), observations["R"].ravel()]
    state = new_search_result()
    rng = np.random.RandomState(ma_seed)
    started = monotonic()
    while state["hit"] is None and state["evaluations"] < A4_MA_CAP:
        count = min(MA_BATCH_SIZE, A4_MA_CAP - state["evaluations"])
        draws = rng.random_sample((count, 6))
        kernels = ma_kernels(draws, len(reports[0]))
        for j in range(count):
            score, series = ma_candidate(kernels[j], reports)
            state["evaluations"] += 1
            if score is None:
                continue
            state["eligible"] += 1
            incumbent = -1
            if state["best"] is not None:
                incumbent = state["best"]
            if score > incumbent:
                p = draws[j, :3]
                state["best"] = score
                state["params"] = np.r_[p, DELAY_MEAN_SCALE * draws[j, 3:] * p]
                state["reconstruction"] = series
                record_first_hit(state, score, monotonic() - started)
                if state["hit"]:
                    break
    state["seconds"] = monotonic() - started
    return state


def run_ma_stage(realizations):
    context = mp.get_context("spawn")
    workers = min(len(realizations), WORKERS)
    start_event = context.Event()
    arrived = context.Value("i", 0)
    results = [None] * len(realizations)
    started = monotonic()
    with ProcessPoolExecutor(workers, mp_context=context, initializer=start_ma_worker,
                             initargs=(start_event, arrived, workers)) as pool:
        jobs = {}
        for index in range(len(realizations)):
            data = realizations[index]
            jobs[pool.submit(run_ma, data["observations"], data["ma_seed"])] = index
        for job in tqdm(as_completed(jobs), total=len(jobs), desc="Random search"):
            result = job.result()
            result["status"] = search_status(result)
            results[jobs[job]] = result
    return results, monotonic() - started


def comparison_nrmse(truth, series):
    if series is None:
        return None
    _, _, overall = reconstruction_fidelity(truth, series)
    if np.isfinite(overall):
        return float(overall)
    return None


def comparison_rows(realizations, results):
    rows = []
    for index in range(len(realizations)):
        data = realizations[index]
        retries = data["generation_retries"]
        evaluations = 0
        seconds = 0
        for rejected in data["rejected"]:
            retries += rejected["delay_redraws"]
            evaluations += rejected["evaluations"]
            seconds += rejected["seconds"]
        row = {
            "realization": index + 1,
            "replacements": len(data["rejected"]),
            "generation_retries": retries,
            "rejected_evaluations": evaluations,
            "rejected_seconds": seconds,
            "delayed_NRMSE": comparison_nrmse(data["truth"], active_reports(data["observations"])),
        }
        for method in METHODS:
            result = results[method][index]
            row[method + "_status"] = result["status"]
            row[method + "_OBJ"] = result["best"]
            row[method + "_evaluations"] = result["evaluations"]
            row[method + "_solve_s"] = result["seconds"]
            row[method + "_NRMSE"] = comparison_nrmse(data["truth"], result["reconstruction"])
        for name in ("solve_s", "OBJ", "NRMSE"):
            brdd = row["brdd_" + name]
            ma = row["ma_" + name]
            row["brdd_minus_ma_" + name] = None
            if brdd is not None and ma is not None:
                row["brdd_minus_ma_" + name] = brdd - ma
        rows.append(row)
    return rows


def comparison_summary(rows):
    summary = {}
    for column in SUMMARY_COLUMNS:
        values = []
        for row in rows:
            if row[column] is not None:
                values.append(row[column])
        q1 = median = q3 = iqr = None
        if values:
            q1, median, q3 = np.percentile(values, (25, 50, 75)).tolist()
            iqr = q3 - q1
        summary[column] = {"n": len(values), "median": median, "Q1": q1, "Q3": q3, "IQR": iqr}
    return summary


def format_interval(entry):
    if not entry["n"]:
        return "—"
    return f"{entry['median']:.4f} [{entry['Q1']:.4f}, {entry['Q3']:.4f}]"


def format_number(value, digits):
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def comparison_text(rows, summary, stage_seconds, screening):
    lines = ["B-RDD and Ma paired comparison", screening, "", "Stage times"]
    lines.append(f"  {'Generation + B-RDD':<19}  {stage_seconds['brdd']:.3f} s")
    lines.append(f"  {'Ma':<19}  {stage_seconds['ma']:.3f} s")
    if len(rows) > 1:
        lines.append("")
        lines.append("Across realizations — median [Q1, Q3]")
        lines.append(f"{'Measure':<12}  {'B-RDD':<27}  {'Ma':<27}  B-RDD minus Ma (pairs)")
        for key, label in (("solve_s", "Solve (s)"), ("OBJ", "OBJ"), ("NRMSE", "NRMSE")):
            difference = summary["brdd_minus_ma_" + key]
            lines.append(f"{label:<12}  {format_interval(summary['brdd_' + key]):<27}  "
                         f"{format_interval(summary['ma_' + key]):<27}  "
                         f"{format_interval(difference)} ({difference['n']})")
        lines.append(f"Delayed baseline NRMSE  {format_interval(summary['delayed_NRMSE'])}")
    lines.append("")
    lines.append(f"{'Realization':>11}  {'Method':<8}  {'OBJ':>7}  {'NRMSE':>7}  {'Evals':>10}  {'Solve (s)':>10}")
    for row in rows:
        lines.append(f"{row['realization']:>11}  {'Delayed':<8}  {'—':>7}  {format_number(row['delayed_NRMSE'], 4):>7}"
                     f"  {'—':>10}  {'—':>10}")
        for method, label in (("brdd", "B-RDD"), ("ma", "Ma")):
            lines.append(f"{'':11}  {label:<8}  {format_number(row[method + '_OBJ'], 4):>7}  "
                         f"{format_number(row[method + '_NRMSE'], 4):>7}  {row[method + '_evaluations']:>10,}  "
                         f"{format_number(row[method + '_solve_s'], 3):>10}")
    return "\n".join(lines) + "\n"


def write_comparison_report(realizations, results, stage_seconds):
    rows = comparison_rows(realizations, results)
    summary = comparison_summary(rows)
    redraws = 0
    replaced = 0
    evaluations = 0
    seconds = 0
    for row in rows:
        redraws += row["generation_retries"]
        replaced += row["replacements"]
        evaluations += row["rejected_evaluations"]
        seconds += row["rejected_seconds"]
    screening = (f"{INCLUSION_RULE}. Redrew reporting delays {redraws} times.\n"
                 f"Compared {len(rows)} datasets with an admissible B-RDD reconstruction. "
                 f"Replaced {replaced} datasets ({evaluations:,} B-RDD evaluations, {seconds:.1f} s).")
    run = {"realizations": len(rows), "target": TARGET, "brdd_cap": A4_BRDD_CAP, "ma_cap": A4_MA_CAP,
           "brdd_stage_s": stage_seconds["brdd"], "ma_stage_s": stage_seconds["ma"]}
    fields = ["realization", "delayed_NRMSE"]
    for method in METHODS:
        for name in ("solve_s", "evaluations", "OBJ", "NRMSE", "status"):
            fields.append(f"{method}_{name}")
    fields = fields + ["replacements", "rejected_evaluations", "rejected_seconds"] + list(run)
    with open(A4_RESULTS / "comparison.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            combined = dict(row)
            combined.update(run)
            writer.writerow(combined)
    text = comparison_text(rows, summary, stage_seconds, screening)
    (A4_RESULTS / "comparison.txt").write_text(text, encoding="utf-8")


def run_comparison():
    make_dir(A4_RESULTS)
    with open(A4_RESULTS / "configuration.json", "w", encoding="utf-8") as handle:
        json.dump(configuration(), handle, indent=2)
    realizations, brdd_results, brdd_seconds = run_brdd_stage()
    ma_results, ma_seconds = run_ma_stage(realizations)
    results = {"brdd": brdd_results, "ma": ma_results}
    write_comparison_report(realizations, results, {"brdd": brdd_seconds, "ma": ma_seconds})
