import numpy as np
from scipy.linalg import solve_triangular, toeplitz
from scipy.stats import gamma, nbinom

from config import (DELAY_MEAN_SCALE, EXTRA_DELAY_MEAN, LAMBDA_CAP, LAMBDA_SCALE, REAL_DATA_ALLOWED_NEGATIVES,
                    TARGET, THETA_CAP, THETA_PUSH, THETA_PUSH_STRENGTH)
from data_io import save_npz


def polya_aeppli_pmf(lam, theta, threshold=1e-12):
    values = []
    z = lam * theta / (1 - theta)
    first = np.exp(-lam)
    values.append(first)
    if first < threshold:
        pmf = np.array(values)
        return pmf / pmf.sum()
    values.append(first * (1 - theta) * z)
    n = 1
    while True:
        following = ((2 * n + z) / (n + 1)) * (1 - theta) * values[n] + \
                    ((1 - n) / (n + 1)) * (1 - theta) ** 2 * values[n - 1]
        if following < threshold:
            break
        values.append(following)
        n += 1
    pmf = np.array(values)
    return pmf / pmf.sum()


def delay_kernels(lam, p, days):
    q = 1 - p
    lp = lam * p
    pmf = np.empty((days,) + np.shape(lam))
    pmf[0] = np.exp(-lam)
    if days > 1:
        pmf[1] = pmf[0] * lp
    for n in range(2, days):
        pmf[n] = (((2 * n - 2) * q + lp) * pmf[n - 1] + (2 - n) * q * q * pmf[n - 2]) / n
    return np.moveaxis(pmf, 0, -1)


def pmf_moments(pmf):
    delays = np.arange(len(pmf))
    mean = float(np.sum(delays * pmf))
    variance = float(np.sum(delays ** 2 * pmf) - mean ** 2)
    return mean, variance


def point_mass_at_zero(kmax):
    pmf = np.zeros(int(max(kmax, 0)) + 1)
    pmf[0] = 1.0
    return pmf


def finalize_pmf(pmf, threshold=1e-12):
    pmf = np.asarray(pmf, dtype=float)
    pmf[pmf < 0] = 0.0
    total = pmf.sum()
    if total <= 0:
        result = np.zeros_like(pmf)
        result[0] = 1.0
        return result
    pmf = pmf / total
    kept = np.where(pmf >= threshold)[0]
    if len(kept):
        pmf = pmf[: kept[-1] + 1]
    return pmf / pmf.sum()


def discretized_gamma_pmf(mean, variance, kmax):
    if mean <= 1e-9 or variance <= 1e-12:
        return point_mass_at_zero(kmax)
    shape = mean ** 2 / variance
    scale = variance / mean
    edges = np.empty(kmax + 2)
    edges[0] = 0.0
    edges[1:] = np.arange(kmax + 1) + 0.5
    cdf = gamma.cdf(edges, a=shape, scale=scale)
    return finalize_pmf(np.diff(cdf))


def negative_binomial_pmf(mean, variance, kmax):
    if mean <= 1e-9:
        return point_mass_at_zero(kmax)
    variance = max(variance, mean * (1.0 + 1e-3))
    p = mean / variance
    r = mean ** 2 / (variance - mean)
    return finalize_pmf(nbinom.pmf(np.arange(kmax + 1), r, p))


def moment_matched_kernels(lam, theta, days, distribution):
    kernels = np.zeros((3, days))
    for j in range(3):
        polya_aeppli = polya_aeppli_pmf(lam[j], theta[j])
        mean, variance = pmf_moments(polya_aeppli)
        kmax = int(min(500, max(len(polya_aeppli), mean + 15 * np.sqrt(max(variance, 0.0)) + 10)))
        if distribution == "gamma":
            pmf = discretized_gamma_pmf(mean, variance, kmax)
        else:
            pmf = negative_binomial_pmf(mean, variance, kmax)
        pmf = pmf[:days]
        kernels[j, :len(pmf)] = pmf
    return kernels


def kernels_for(distribution, lam, p, days):
    if distribution == "pa":
        return delay_kernels(lam, p, days)
    return moment_matched_kernels(lam, p, days, distribution)


def delay_parameters(draws):
    draws = np.asarray(draws)
    p = draws[..., :3]
    return DELAY_MEAN_SCALE * draws[..., 3:] * p, p


def ma_kernels(draws, days):
    lam, p = delay_parameters(draws)
    return delay_kernels(lam, p, days)


def objective(active, recoveries, deaths):
    if len(active) < 3:
        return np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        lagged = np.corrcoef([active[:-1].ravel(), recoveries[1:].ravel(), deaths[1:].ravel()])
        same_day = np.corrcoef(recoveries.ravel(), deaths.ravel())[0, 1]
    return float(lagged[0, 1] * lagged[0, 2] * same_day)


def ma_candidate(kernels, reports, real_data=False):
    allowed = 0
    if real_data:
        allowed = REAL_DATA_ALLOWED_NEGATIVES
    flows = []
    for kernel, observed in zip(kernels, reports):
        if kernel[0] <= 0:
            return None, None
        flow = solve_triangular(toeplitz(kernel), observed.ravel(), lower=True, check_finite=False)
        if not np.isfinite(flow).all() or np.count_nonzero(flow < 0) > allowed:
            return None, None
        flows.append(flow)
    deaths, incidence, recoveries = flows
    active = incidence.cumsum() - recoveries.cumsum() - deaths.cumsum()
    if not np.isfinite(active).all() or np.count_nonzero(active < 0) > allowed:
        return None, None
    score = objective(active, recoveries, deaths)
    if not np.isfinite(score) or (real_data and score <= 0):
        return None, None
    return score, {"I": active[:, None], "R": recoveries[:, None], "D": deaths[:, None]}


def active_reports(events):
    active = events["I"].cumsum(axis=0) - events["R"].cumsum(axis=0) - events["D"].cumsum(axis=0)
    return {"I": active, "R": events["R"], "D": events["D"]}


def draw_delays(rng, nodes):
    theta = rng.random((nodes, 3))
    death_mean = rng.random((nodes, 1))
    infection_mean = death_mean + EXTRA_DELAY_MEAN * rng.random((nodes, 1))
    recovery_mean = death_mean + EXTRA_DELAY_MEAN * rng.random((nodes, 1))
    means = np.hstack((infection_mean, recovery_mean, death_mean))
    return {"lambda_params": means * theta, "theta_params": theta}


def amplify_delays(parameters):
    lam = parameters["lambda_params"] * LAMBDA_SCALE
    theta = parameters["theta_params"].astype(float).copy()
    theta = (1.0 - THETA_PUSH_STRENGTH) * theta + THETA_PUSH_STRENGTH * THETA_PUSH
    parameters["theta_params"] = np.clip(theta, 0.01, THETA_CAP)
    upper = np.minimum(LAMBDA_CAP, DELAY_MEAN_SCALE * parameters["theta_params"])
    parameters["lambda_params"] = np.clip(lam, 0.01, upper)


def delay_node(parameters, node, flows, distributions, days, reports, require_peak):
    lam = parameters["lambda_params"][node]
    p = parameters["theta_params"][node]
    lowest_score = 1.0
    for distribution in distributions:
        kernels = kernels_for(distribution, lam, p, days)
        observed = []
        for flow, kernel in zip(flows, kernels):
            observed.append(np.convolve(flow, kernel)[:days])
        incidence, recoveries, deaths = observed
        score, _ = ma_candidate(kernels[[2, 0, 1]], (deaths, incidence, recoveries))
        if score is None or score <= TARGET:
            return None
        lowest_score = min(lowest_score, score)
        if require_peak and (incidence - recoveries - deaths).cumsum()[np.argmax(recoveries + deaths)] <= 0:
            return None
        reports[distribution]["I"][:, node] = incidence
        reports[distribution]["R"][:, node] = recoveries
        reports[distribution]["D"][:, node] = deaths
    return lowest_score


def generate_delayed_reports(parameters, truth, distributions, amplify=False, require_peak=False):
    nodes = parameters["num_nodes"]
    days = len(truth["I"])
    reports = {}
    for distribution in distributions:
        reports[distribution] = {}
        for key in ("I", "R", "D"):
            reports[distribution][key] = np.empty((days, nodes))
    if "delay_retries" not in parameters:
        parameters["delay_retries"] = np.zeros(nodes, dtype=int)
    retries = parameters["delay_retries"]
    reference_scores = np.empty(nodes)
    for node in range(nodes):
        flows = [truth["incidence"][:, node], truth["R"][:, node], truth["D"][:, node]]
        while True:
            score = delay_node(parameters, node, flows, distributions, days, reports, require_peak)
            if score is not None:
                reference_scores[node] = score
                break
            retries[node] += 1
            seed = np.random.SeedSequence(parameters["seed"], spawn_key=(node, int(retries[node])))
            replacement = draw_delays(np.random.default_rng(seed), 1)
            if amplify:
                amplify_delays(replacement)
            for key in replacement:
                parameters[key][node] = replacement[key][0]
    parameters["known_delay_obj"] = reference_scores
    return reports


def inject_reporting_delay(parameters, truth, address=None, require_peak=False):
    reports = generate_delayed_reports(parameters, truth, ["pa"], require_peak=require_peak)["pa"]
    if address is not None:
        save_npz(address / "parameters.npz", parameters)
        save_npz(address / "reported.npz", reports)
    return reports
