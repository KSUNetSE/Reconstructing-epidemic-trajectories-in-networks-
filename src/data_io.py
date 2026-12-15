from pathlib import Path

import numpy as np

from config import SMOOTHING_WINDOW


def make_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_npz(path, data):
    np.savez_compressed(path, data=data)


def load_npz(path):
    with np.load(path, allow_pickle=True) as archive:
        return archive["data"].item()


def smooth_daily_counts(counts):
    half_window = SMOOTHING_WINDOW // 2
    window = np.ones(SMOOTHING_WINDOW) / SMOOTHING_WINDOW
    return np.convolve(np.pad(counts, half_window), window, mode="valid")


def load_scores(path):
    scores = []
    values = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line == "SCORES_START":
                values = {}
            elif line == "SCORES_END":
                scores.append(values)
                values = None
            elif values is not None:
                key, value = line.split("=", 1)
                values[key] = float(value)
    return scores
