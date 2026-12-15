import csv
import hashlib
from functools import partial
from multiprocessing import get_context
from time import perf_counter

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import minimize
from scipy.stats import t as student_t
from tqdm import tqdm

from config import (A3_NODES, A3_REALIZATIONS, A3_RESULTS, A3_TOPOLOGY, WORKERS, COEFFICIENT_CEILING,
                    COEFFICIENT_FLOOR, COVARIANCE_TOLERANCE, FILTERPY_BOUNDS, FILTERPY_FTOL, FILTERPY_GTOL,
                    FILTERPY_MAXFUN, FILTERPY_MAXITER, FILTERPY_STARTS, INITIAL_LEVEL_VARIANCE, INITIAL_TREND_VARIANCE,
                    SCALE_FLOOR, SEED, VARIANCE_CEILING, VARIANCE_FLOOR)
from data_io import make_dir
from delay import active_reports, inject_reporting_delay, polya_aeppli_pmf
from networks import build_parameters
from reconstruction import fit_delay_params, reconstruct_series
from simulation import generate_ground_truth

COMPARTMENTS = ("I", "R", "D")
METHODS = ("reported", "brdd", "filterpy")
METRICS = ("nrmse", "pearson")
FILTER_ERRORS = (ValueError, FloatingPointError, np.linalg.LinAlgError)


def root_mean_square(values):
    maximum = np.max(np.abs(values), axis=0)
    divisor = np.where(maximum > 0, maximum, 1.0)
    return maximum * np.sqrt(np.mean((values / divisor) ** 2, axis=0))


def innovation_inverse(matrix):
    factor = cho_factor((matrix + matrix.T) * 0.5, lower=True)
    return cho_solve(factor, np.eye(len(matrix)))


def psd_inverse(matrix):
    values, vectors = eigh((matrix + matrix.T) * 0.5)
    cutoff = COVARIANCE_TOLERANCE * max(1.0, float(np.max(np.abs(values))))
    if values[0] < -cutoff:
        return np.full_like(matrix, np.nan)
    keep = values > cutoff
    return (vectors[:, keep] / values[keep]) @ vectors[:, keep].T


def parameter_limits():
    delay_bounds = np.asarray(FILTERPY_BOUNDS, dtype=float).reshape(6, 2)
    coefficient_bounds = np.tile(np.log([COEFFICIENT_FLOOR, COEFFICIENT_CEILING]), (2, 1))
    variance_bounds = np.tile(np.log([VARIANCE_FLOOR, VARIANCE_CEILING]), (5, 1))
    return np.vstack([delay_bounds, coefficient_bounds, variance_bounds])


def make_filter(parameters, length, scales):
    coefficients = np.r_[1.0, np.exp(parameters[6:8])]
    variances = np.exp(parameters[8:13])
    kf = KalmanFilter(dim_x=length + 1, dim_z=3)
    kf.x = np.zeros(length + 1)
    kf.P = np.zeros((length + 1, length + 1))
    kf.P[0, 0] = INITIAL_LEVEL_VARIANCE
    kf.P[1, 1] = INITIAL_TREND_VARIANCE
    kf.F = np.zeros_like(kf.P)
    kf.F[0, :2] = 1.0
    kf.F[1, 1] = 1.0
    if length > 1:
        kf.F[2, 0] = 1.0
    if length > 2:
        kf.F[3:, 2:-1] = np.eye(length - 2)
    kf.Q = np.zeros_like(kf.P)
    kf.Q[0, 0] = variances[0]
    kf.Q[1, 1] = variances[1]
    kf.R = np.diag(variances[2:])
    kf.H = np.zeros((3, length + 1))
    for j in range(3):
        kernel = polya_aeppli_pmf(parameters[j], parameters[j + 3])
        weights = kernel[:length] * coefficients[j] * scales[0] / scales[j]
        kf.H[j, 0] = weights[0]
        kf.H[j, 2:len(weights) + 1] = weights[1:]
    kf.inv = innovation_inverse
    return kf, coefficients


def predict_history(kf, indices):
    mean = kf.x[indices].copy()
    mean[0] += kf.x[1]
    left = kf.P[indices, :].copy()
    left[0] += kf.P[1]
    covariance = left[:, indices].copy()
    covariance[:, 0] += left[:, 1]
    kf.x = mean
    kf.P = covariance + kf.Q
    kf.x_prior = kf.x.copy()
    kf.P_prior = kf.P.copy()


def forward_pass(parameters, observations, scales, keep_states):
    length = len(observations)
    kf, coefficients = make_filter(parameters, length, scales)
    indices = np.r_[0, 1, 0, np.arange(2, length)]
    means = []
    covariances = []
    log_likelihood = 0.0
    for t in range(length):
        if t > 0:
            predict_history(kf, indices)
        kf.update(observations[t])
        kf.P = (kf.P + kf.P.T) * 0.5
        if not np.all(np.isfinite(kf.x)) or not np.all(np.isfinite(kf.P)):
            return None
        factor = cho_factor((kf.S + kf.S.T) * 0.5, lower=True)
        innovation = kf.y.reshape(3)
        log_likelihood -= 0.5 * (3 * np.log(2 * np.pi) + 2 * np.log(np.diag(factor[0])).sum()
                                 + innovation @ cho_solve(factor, innovation))
        if keep_states:
            means.append(kf.x.copy())
            covariances.append(kf.P.copy())
    if not np.isfinite(log_likelihood):
        return None
    return kf, coefficients, float(log_likelihood), means, covariances


def log_likelihood(parameters, observations, scales):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = forward_pass(parameters, observations, scales, False)
    if result is None:
        return None
    return result[2]


def smooth(parameters, observations, scales):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = forward_pass(parameters, observations, scales, True)
        if result is None:
            return None
        kf, coefficients, _, means, covariances = result
        smoothed, _, _, _ = kf.rts_smoother(np.asarray(means), np.asarray(covariances), inv=psd_inverse)
        latent = smoothed[:, 0] * scales[0]
        reconstructed = latent[:, None] * coefficients[None, :]
        if not np.all(np.isfinite(reconstructed)):
            return None
    return reconstructed


def negative_log_likelihood(parameters, observations, scales):
    try:
        value = log_likelihood(parameters, observations, scales)
    except FILTER_ERRORS:
        return 1e100
    if value is None:
        return 1e100
    return -value


def fit_start(initial, observations, scales, limits):
    started = perf_counter()
    objective = partial(negative_log_likelihood, observations=observations, scales=scales)
    try:
        result = minimize(objective, initial, method="L-BFGS-B", bounds=limits,
                          options={"maxiter": FILTERPY_MAXITER, "maxfun": FILTERPY_MAXFUN,
                                   "ftol": FILTERPY_FTOL, "gtol": FILTERPY_GTOL})
        outside = np.any(result.x < limits[:, 0]) or np.any(result.x > limits[:, 1])
        value = None
        if not outside:
            value = log_likelihood(result.x, observations, scales)
    except FILTER_ERRORS:
        return None, None, False, perf_counter() - started
    return value, result.x, bool(result.success), perf_counter() - started


def fit_filterpy_node(observed, seed):
    started = perf_counter()
    scales = np.maximum(root_mean_square(observed), SCALE_FLOOR)
    if np.max(np.abs(observed)) <= SCALE_FLOOR:
        return None, False, perf_counter() - started
    scaled = observed / scales
    limits = parameter_limits()
    rng = np.random.default_rng(seed)
    ratio = np.clip(scales[1:] / scales[0], COEFFICIENT_FLOOR, COEFFICIENT_CEILING)
    best_value = None
    best_parameters = None
    best_success = False
    fitting_seconds = 0.0
    for start in range(FILTERPY_STARTS):
        initial = np.empty(13)
        initial[:6] = rng.uniform(limits[:6, 0], limits[:6, 1])
        initial[6:8] = np.log(ratio) + rng.normal(0.0, 0.5, 2)
        initial[8:13] = rng.uniform(np.log(1e-4), np.log(0.1), 5)
        initial = np.clip(initial, limits[:, 0], limits[:, 1])
        value, parameters, success, seconds = fit_start(initial, scaled, scales, limits)
        fitting_seconds += seconds
        if value is not None and (best_value is None or value > best_value):
            best_value = value
            best_parameters = parameters
            best_success = success
    if best_value is None:
        return None, False, fitting_seconds
    smoothing_started = perf_counter()
    try:
        reconstruction = smooth(best_parameters, scaled, scales)
    except FILTER_ERRORS:
        reconstruction = None
    seconds = fitting_seconds + perf_counter() - smoothing_started
    if reconstruction is None:
        return None, False, seconds
    return reconstruction, best_success, seconds


def case_seed(realization, stream):
    text = f"{SEED}:{A3_TOPOLOGY}:{A3_NODES}:{realization}:{stream}"
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def generate_case(realization):
    data_seed = case_seed(realization, "data")
    started = perf_counter()
    parameters = build_parameters(A3_NODES, A3_TOPOLOGY, seed=data_seed)
    ground = generate_ground_truth(parameters)
    reported = inject_reporting_delay(parameters, ground)
    return {
        "realization": realization,
        "data_seed": data_seed,
        "brdd_seed": case_seed(realization, "brdd"),
        "filterpy_seed": case_seed(realization, "filterpy"),
        "ground": ground,
        "reported": reported,
        "generation_seconds": perf_counter() - started,
    }


def fit_node(job):
    reported, node, brdd_seed, filterpy_seed = job
    subset = {}
    for key in COMPARTMENTS:
        subset[key] = reported[key][:, [node]]
    started = perf_counter()
    lam, theta, scores, _ = fit_delay_params(subset, seed=brdd_seed)
    brdd = reconstruct_series(subset, lam, theta)
    brdd_seconds = perf_counter() - started
    brdd_finite = True
    for key in COMPARTMENTS:
        if not np.all(np.isfinite(brdd[key])):
            brdd_finite = False
    brdd_valid = bool(brdd_finite and np.isfinite(scores[0]))
    active = active_reports(subset)
    observed = np.column_stack([active["I"][:, 0], active["R"][:, 0], active["D"][:, 0]])
    node_seed = int(np.random.SeedSequence([filterpy_seed, node]).generate_state(1)[0])
    filterpy, filterpy_valid, filterpy_seconds = fit_filterpy_node(observed, node_seed)
    return {
        "brdd": brdd, "brdd_valid": brdd_valid, "brdd_seconds": brdd_seconds,
        "filterpy": filterpy, "filterpy_valid": filterpy_valid, "filterpy_seconds": filterpy_seconds,
    }


def collect_reconstructions(case, node_results):
    days = len(case["reported"]["I"])
    reconstructions = {"reported": active_reports(case["reported"]), "brdd": {}, "filterpy": {}}
    for key in COMPARTMENTS:
        reconstructions["brdd"][key] = np.full((days, A3_NODES), np.nan)
        reconstructions["filterpy"][key] = np.full((days, A3_NODES), np.nan)
    fit_valid = {"reported": [True] * A3_NODES, "brdd": [], "filterpy": []}
    seconds = {"brdd": 0.0, "filterpy": 0.0}
    for node in range(A3_NODES):
        result = node_results[node]
        for j in range(3):
            key = COMPARTMENTS[j]
            reconstructions["brdd"][key][:, node] = result["brdd"][key][:, 0]
            if result["filterpy"] is not None:
                reconstructions["filterpy"][key][:, node] = result["filterpy"][:, j]
        for method in ("brdd", "filterpy"):
            fit_valid[method].append(result[method + "_valid"])
            seconds[method] += result[method + "_seconds"]
    return reconstructions, fit_valid, seconds


def signal_metrics(truth, estimate):
    truth = np.asarray(truth, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    result = {"nrmse": np.nan, "pearson": np.nan, "nrmse_status": "ok", "pearson_status": "ok"}
    if truth.shape != estimate.shape or truth.ndim != 1 or len(truth) < 2:
        result["nrmse_status"] = "invalid_shape"
        result["pearson_status"] = "invalid_shape"
        return result
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(estimate)):
        result["nrmse_status"] = "nonfinite_series"
        result["pearson_status"] = "nonfinite_series"
        return result
    magnitude = float(np.max(np.abs(truth)))
    if magnitude == 0:
        result["nrmse_status"] = "zero_truth_rms"
    else:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            normalized_truth = truth / magnitude
            error = estimate / magnitude - normalized_truth
            error_scale = float(np.max(np.abs(error)))
            rmse = 0.0
            if error_scale != 0:
                rmse = error_scale * np.sqrt(np.mean((error / error_scale) ** 2))
            result["nrmse"] = float(rmse / np.sqrt(np.mean(normalized_truth ** 2)))
        if not np.isfinite(result["nrmse"]):
            result["nrmse_status"] = "numeric_overflow"
    normalized = []
    for label, series in (("truth", truth), ("estimate", estimate)):
        scale = float(np.max(np.abs(series)))
        if scale:
            centered = series / scale - np.mean(series / scale)
        else:
            centered = np.zeros_like(series)
        norm = np.linalg.norm(centered)
        if norm <= 1e-12 * np.sqrt(len(series)):
            result["pearson_status"] = f"constant_{label}"
            break
        normalized.append(centered / norm)
    if len(normalized) == 2:
        result["pearson"] = float(np.dot(normalized[0], normalized[1]))
    return result


def shape_diagnostics(truth, estimate):
    finite = np.all(np.isfinite(truth)) and np.all(np.isfinite(estimate))
    peak = float(np.max(truth))
    peak_time_error = np.nan
    peak_amplitude_error = np.nan
    if finite and peak > 0:
        peak_time_error = int(np.argmax(estimate) - np.argmax(truth))
        peak_amplitude_error = float((np.max(estimate) - peak) / peak)
    return {
        "peak_time_error_days": peak_time_error,
        "peak_amplitude_relative_error": peak_amplitude_error,
        "negative_values": int(np.count_nonzero(estimate < 0)),
        "nonfinite_values": int(np.count_nonzero(~np.isfinite(estimate))),
    }


def evaluate_realization(ground, reconstructions, fit_valid):
    records = []
    by_method = {}
    for method in METHODS:
        by_method[method] = []
        for node in range(A3_NODES):
            for key in COMPARTMENTS:
                truth = ground[key][:, node]
                estimate = reconstructions[method][key][:, node]
                record = {"method": method, "node": node, "compartment": key,
                          "fit_valid": bool(fit_valid[method][node])}
                record.update(signal_metrics(truth, estimate))
                record.update(shape_diagnostics(truth, estimate))
                records.append(record)
                by_method[method].append(record)
    summaries = {}
    for method in METHODS:
        failed = int(np.count_nonzero(~np.asarray(fit_valid[method], dtype=bool)))
        summaries[method] = {"method": method, "failed_nodes": failed, "total_nodes": A3_NODES}
    for metric in METRICS:
        valid = {}
        finite = {}
        for method in METHODS:
            valid_cells = []
            finite_cells = []
            for record in by_method[method]:
                valid_cells.append(record["fit_valid"] and np.isfinite(record[metric]))
                finite_cells.append(np.isfinite(record[metric]))
            valid[method] = np.array(valid_cells)
            finite[method] = np.array(finite_cells)
        common = np.logical_and.reduce([valid["reported"], valid["brdd"], valid["filterpy"]])
        raw_common = np.logical_and.reduce([finite["reported"], finite["brdd"], finite["filterpy"]])
        for method in METHODS:
            values = []
            for record in by_method[method]:
                values.append(record[metric])
            values = np.array(values)
            summary = summaries[method]
            summary[f"{metric}_mean"] = mean_where(values, valid[method])
            summary[f"{metric}_valid_cells"] = int(valid[method].sum())
            summary[f"{metric}_paired_cells"] = int(common.sum())
            summary[f"{metric}_paired_available_mean"] = mean_where(values, common)
            summary[f"{metric}_paired_mean"] = np.nan
            if common.all():
                summary[f"{metric}_paired_mean"] = float(values.mean())
            summary[f"{metric}_raw_mean"] = mean_where(values, finite[method])
            summary[f"{metric}_raw_cells"] = int(finite[method].sum())
            summary[f"{metric}_raw_paired_cells"] = int(raw_common.sum())
            summary[f"{metric}_raw_paired_mean"] = np.nan
            if raw_common.all():
                summary[f"{metric}_raw_paired_mean"] = float(values.mean())
    rows = []
    for method in METHODS:
        rows.append(summaries[method])
    return records, rows


def mean_where(values, mask):
    if mask.any():
        return float(values[mask].mean())
    return np.nan


def uncertainty(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    count = len(values)
    mean = np.nan
    if count:
        mean = float(values.mean())
    half_width = np.nan
    if count > 1:
        half_width = float(student_t.ppf(0.975, count - 1) * values.std(ddof=1) / np.sqrt(count))
    return {"count": count, "mean": mean, "ci95_low": mean - half_width, "ci95_high": mean + half_width}


def add_uncertainty(result, prefix, values):
    stats = uncertainty(values)
    for key in stats:
        result[f"{prefix}_{key}"] = stats[key]


def summarize_realizations(rows):
    summary = []
    for method in METHODS:
        selected = []
        for row in rows:
            if row["method"] == method:
                selected.append(row)
        for metric in METRICS:
            result = {"topology": A3_TOPOLOGY, "num_nodes": A3_NODES, "method": method, "metric": metric,
                      "realizations": len(selected)}
            for key in ("failed_nodes", "total_nodes"):
                result[key] = sum(row[key] for row in selected)
            for name in ("valid_cells", "paired_cells", "raw_cells", "raw_paired_cells"):
                result[name] = sum(row[f"{metric}_{name}"] for row in selected)
            for prefix, key in (("unpaired", f"{metric}_mean"), ("paired", f"{metric}_paired_mean"),
                                ("raw", f"{metric}_raw_mean"), ("raw_paired", f"{metric}_raw_paired_mean")):
                values = []
                for row in selected:
                    values.append(row[key])
                add_uncertainty(result, prefix, values)
            seconds = []
            for row in selected:
                seconds.append(row["method_seconds"])
            result["mean_fit_reconstruction_seconds"] = uncertainty(seconds)["mean"]
            summary.append(result)
    brdd = {}
    filterpy = {}
    for row in rows:
        if row["method"] == "brdd":
            brdd[row["realization"]] = row
        if row["method"] == "filterpy":
            filterpy[row["realization"]] = row
    realizations = sorted(brdd.keys() & filterpy.keys())
    for metric in METRICS:
        paired = []
        raw_paired = []
        for realization in realizations:
            paired.append(filterpy[realization][f"{metric}_paired_mean"] - brdd[realization][f"{metric}_paired_mean"])
            raw_paired.append(filterpy[realization][f"{metric}_raw_paired_mean"]
                              - brdd[realization][f"{metric}_raw_paired_mean"])
        result = {"topology": A3_TOPOLOGY, "num_nodes": A3_NODES, "method": "filterpy_minus_brdd",
                  "metric": metric, "realizations": len(paired)}
        add_uncertainty(result, "paired", paired)
        add_uncertainty(result, "raw_paired", raw_paired)
        summary.append(result)
    return summary


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    return value


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            cleaned = {}
            for key in row:
                cleaned[key] = csv_value(row[key])
            writer.writerow(cleaned)


def run_filterpy_comparison():
    make_dir(A3_RESULTS / "node_metrics")
    cases = []
    for realization in tqdm(range(A3_REALIZATIONS), desc="Datasets"):
        cases.append(generate_case(realization))
    jobs = []
    for case in cases:
        for node in range(A3_NODES):
            jobs.append((case["reported"], node, case["brdd_seed"], case["filterpy_seed"]))
    node_results = []
    with get_context("spawn").Pool(WORKERS) as pool:
        for result in tqdm(pool.imap(fit_node, jobs), total=len(jobs), desc="Node fits"):
            node_results.append(result)
    rows = []
    for index in tqdm(range(len(cases)), desc="Realizations"):
        case = cases[index]
        results = node_results[index * A3_NODES:(index + 1) * A3_NODES]
        reconstructions, fit_valid, seconds = collect_reconstructions(case, results)
        started = perf_counter()
        records, realization_rows = evaluate_realization(case["ground"], reconstructions, fit_valid)
        evaluation_seconds = perf_counter() - started
        fitting_seeds = {"reported": None, "brdd": case["brdd_seed"], "filterpy": case["filterpy_seed"]}
        method_seconds = {"reported": 0.0, "brdd": seconds["brdd"], "filterpy": seconds["filterpy"]}
        for row in realization_rows:
            method = row["method"]
            row["topology"] = A3_TOPOLOGY
            row["num_nodes"] = A3_NODES
            row["realization"] = case["realization"]
            row["data_seed"] = case["data_seed"]
            row["fitting_seed"] = fitting_seeds[method]
            row["method_seconds"] = method_seconds[method]
            row["generation_seconds"] = case["generation_seconds"]
            row["evaluation_seconds"] = evaluation_seconds
            rows.append(row)
        label = f"{A3_TOPOLOGY}_n{A3_NODES}_r{case['realization']:03d}"
        write_csv(A3_RESULTS / "node_metrics" / f"{label}.csv", records)
    write_csv(A3_RESULTS / "realization_metrics.csv", rows)
    write_csv(A3_RESULTS / "summary.csv", summarize_realizations(rows))
