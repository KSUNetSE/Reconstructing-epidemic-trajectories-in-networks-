import time
from functools import partial
from multiprocessing import get_context

import numpy as np
from scipy.optimize import differential_evolution

from config import (MAX_GENERATIONS, MUTATION, POPSIZE, REAL_DATA_PADDING_DAYS, RECOMBINATION, SEARCH_BOUNDS, SEED,
                    TARGET)
from data_io import save_npz, smooth_daily_counts
from delay import delay_kernels, delay_parameters, ma_candidate, ma_kernels
from reports import write_optimization_report


def reconstruct_series(series, lam, theta, ranges=None):
    inferred = {}
    for key in ("I", "R", "D"):
        inferred[key] = np.zeros(series[key].shape)
    for node in range(len(lam)):
        if ranges is None:
            window = slice(None)
        else:
            window = slice(ranges[node][0], ranges[node][1])
        reports = [series["D"][window, node], series["I"][window, node], series["R"][window, node]]
        kernels = delay_kernels(lam[node, [2, 0, 1]], theta[node, [2, 0, 1]], len(reports[0]))
        _, result = ma_candidate(kernels, reports, real_data=ranges is not None)
        for key in inferred:
            if result is None:
                inferred[key][window, node] = np.nan
            else:
                inferred[key][window, node] = result[key][:, 0]
    return inferred


def delay_fit_objective(params, infected, recovered, dead, real_data=False):
    kernels = ma_kernels(params, len(infected))
    score, _ = ma_candidate(kernels, (dead, infected, recovered), real_data)
    if score is None:
        return float("inf")
    return -score


def reached_target(xk, convergence, objective, threshold):
    return -objective(xk) >= threshold


def fit_nodes(series, ranges, seed, evaluate, stop_threshold, mutation, recombination, max_generations):
    lam_values = []
    theta_values = []
    scores = []
    for node in range(series["I"].shape[1]):
        if ranges is None:
            infected = series["I"][:, [node]]
            recovered = series["R"][:, [node]]
            dead = series["D"][:, [node]]
        else:
            start, end = ranges[node]
            infected = series["I"][start:end, [node]]
            recovered = series["R"][start:end, [node]]
            dead = series["D"][start:end, [node]]
        objective = partial(delay_fit_objective, infected=infected, recovered=recovered, dead=dead,
                            real_data=ranges is not None)
        callback = partial(reached_target, objective=objective, threshold=stop_threshold)
        result = differential_evolution(
            objective, SEARCH_BOUNDS, strategy="rand1bin", popsize=POPSIZE,
            mutation=mutation, recombination=recombination, maxiter=max_generations,
            callback=callback, seed=seed, updating="deferred", polish=False, workers=evaluate,
        )
        scores.append(-result.fun)
        lam, theta = delay_parameters(result.x)
        lam_values.append(lam[[1, 2, 0]])
        theta_values.append(theta[[1, 2, 0]])
    return np.array(lam_values), np.array(theta_values), scores


def fit_delay_params(series, seed=SEED, workers=1, ranges=None, stop_threshold=TARGET,
                     max_generations=MAX_GENERATIONS, mutation=MUTATION, recombination=RECOMBINATION):
    started = time.perf_counter()
    if workers == 1:
        lam, theta, scores = fit_nodes(series, ranges, seed, 1, stop_threshold, mutation, recombination,
                                       max_generations)
    else:
        with get_context("spawn").Pool(workers) as pool:
            lam, theta, scores = fit_nodes(series, ranges, seed, pool.map, stop_threshold, mutation, recombination,
                                           max_generations)
    return lam, theta, scores, time.perf_counter() - started


def pad_real_data(series, ranges, num_nodes):
    padded = {}
    for key in series:
        padded[key] = np.zeros((len(series[key]) + REAL_DATA_PADDING_DAYS, num_nodes))
    for node in range(num_nodes):
        start, end = ranges[node]
        for key in series:
            smoothed = smooth_daily_counts(series[key][start:end, node])
            padded[key][start + REAL_DATA_PADDING_DAYS:end + REAL_DATA_PADDING_DAYS, node] = smoothed
    padded_ranges = []
    for start, end in ranges:
        padded_ranges.append((start, end + REAL_DATA_PADDING_DAYS))
    return padded, padded_ranges


def reconstruct_from_reported(parameters, series, address=None, ranges=None, seed=SEED, workers=1):
    started = time.time()
    if ranges is not None:
        series, ranges = pad_real_data(series, ranges, parameters["num_nodes"])
    lam, theta, scores, fit_seconds = fit_delay_params(series, seed=seed, workers=workers, ranges=ranges)
    inferred = reconstruct_series(series, lam, theta, ranges)
    if ranges is not None:
        for key in inferred:
            inferred[key] = inferred[key][REAL_DATA_PADDING_DAYS:]
    if address is not None:
        save_npz(address / "inferred.npz", inferred)
        write_optimization_report(parameters, scores, lam, theta, fit_seconds, address / "report.txt")
    return inferred, time.time() - started
