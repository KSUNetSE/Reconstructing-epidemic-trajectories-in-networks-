import numpy as np

from config import MAX_LAG


def lagged_cross_correlation(source, target):
    source = (source - np.mean(source)) / (np.std(source) + 1e-9)
    target = (target - np.mean(target)) / (np.std(target) + 1e-9)
    n = len(source)
    correlations = np.correlate(target, source, mode="full")
    positive_lags = correlations[n:n + MAX_LAG]
    if len(positive_lags) == 0:
        return 0.0
    return np.max(positive_lags) / n


def rank_by_influence(infected):
    num_nodes = infected.shape[1]
    influence = np.zeros(num_nodes)
    for source in range(num_nodes):
        for target in range(num_nodes):
            if source != target:
                influence[source] += lagged_cross_correlation(infected[:, source], infected[:, target])
    return np.argsort(influence)[::-1]


def rank_influential_nodes(truth, reported, inferred):
    return {
        "truth": rank_by_influence(truth["I"]),
        "noisy": rank_by_influence(reported["I"]),
        "recovered": rank_by_influence(inferred["I"]),
    }
