import numpy as np
from scipy.stats import kendalltau, spearmanr

from config import RBO_P, TOP_K_FRACTION


def jaccard_at_k(truth_set, recovered_set):
    union = len(truth_set.union(recovered_set))
    if union == 0:
        return 1.0
    return len(truth_set.intersection(recovered_set)) / union


def average_precision_at_k(truth, recovered, k):
    truth_set = set(truth[:k])
    score = 0.0
    hits = 0.0
    for position in range(len(recovered[:k])):
        if recovered[position] in truth_set:
            hits += 1.0
            score += hits / (position + 1.0)
    if hits == 0:
        return 0.0
    return score / hits


def rank_biased_overlap(truth, recovered, p):
    truth_seen = set()
    recovered_seen = set()
    score = 0.0
    for depth in range(max(len(truth), len(recovered))):
        if depth < len(truth):
            truth_seen.add(truth[depth])
        if depth < len(recovered):
            recovered_seen.add(recovered[depth])
        agreement = len(truth_seen.intersection(recovered_seen))
        score += (p ** depth) * (agreement / (depth + 1.0))
    return (1.0 - p) * score


def compute_ranking_metrics(num_nodes, rankings):
    truth = rankings["truth"]
    noisy = rankings["noisy"]
    recovered = rankings["recovered"]
    k = max(1, int(num_nodes * TOP_K_FRACTION))
    truth_top = set(truth[:k])
    noisy_top = set(noisy[:k])
    recovered_top = set(recovered[:k])
    truth_positions = np.argsort(truth)
    recovered_positions = np.argsort(recovered)
    noisy_positions = np.argsort(noisy)
    return {
        "spearman_recovered_vs_truth": spearmanr(truth_positions, recovered_positions)[0],
        "spearman_noisy_vs_truth": spearmanr(truth_positions, noisy_positions)[0],
        "kendall_recovered_vs_truth": kendalltau(truth_positions, recovered_positions)[0],
        "kendall_noisy_vs_truth": kendalltau(truth_positions, noisy_positions)[0],
        "jaccard_recovered_vs_truth": jaccard_at_k(truth_top, recovered_top),
        "jaccard_noisy_vs_truth": jaccard_at_k(truth_top, noisy_top),
        "avg_precision_k_recovered_vs_truth": average_precision_at_k(truth, recovered, k),
        "avg_precision_k_noisy_vs_truth": average_precision_at_k(truth, noisy, k),
        "rbo_recovered_vs_truth": rank_biased_overlap(truth, recovered, RBO_P),
        "rbo_noisy_vs_truth": rank_biased_overlap(truth, noisy, RBO_P),
    }


def reconstruction_fidelity(ground, inferred):
    per_compartment = {}
    for key in ("I", "R", "D"):
        correlations = []
        errors = []
        for node in range(ground[key].shape[1]):
            truth = ground[key][:, node].astype(float)
            estimate = inferred[key][:, node].astype(float)
            mask = np.isfinite(truth) & np.isfinite(estimate)
            if mask.sum() < 3:
                continue
            truth = truth[mask]
            estimate = estimate[mask]
            if np.std(truth) < 1e-12 or np.std(estimate) < 1e-12:
                continue
            correlations.append(np.corrcoef(truth, estimate)[0, 1])
            spread = truth.max() - truth.min()
            if spread > 1e-12:
                errors.append(np.sqrt(np.mean((truth - estimate) ** 2)) / spread)
        correlation = np.nan
        if correlations:
            correlation = float(np.mean(correlations))
        error = np.nan
        if errors:
            error = float(np.mean(errors))
        per_compartment[key] = {"corr": correlation, "nrmse": error}
    corr_values = []
    nrmse_values = []
    for key in ("I", "R", "D"):
        corr_values.append(per_compartment[key]["corr"])
        nrmse_values.append(per_compartment[key]["nrmse"])
    return per_compartment, float(np.nanmean(corr_values)), float(np.nanmean(nrmse_values))
