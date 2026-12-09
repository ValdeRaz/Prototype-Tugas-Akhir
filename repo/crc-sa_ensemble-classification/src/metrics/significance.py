import numpy as np
from tqdm import tqdm

from .full import INTERVAL_METRICS, all_metrics

NAMES = INTERVAL_METRICS


def _metrics(pred, score, truth):
    """pred and score are [repeat, sample]; returns each metric averaged over repeats (undefined if undefined in any repeat)."""
    rows = [all_metrics(truth, p, s) for p, s in zip(pred, score)]
    return np.array([np.mean([row[name] for row in rows]) for name in NAMES])


def paired_bootstrap(arrays, truth, n_boot, seed):
    """arrays maps a method key to (pred, score), each [repeat, sample]; the same resampled patients score every method."""
    pos, neg = np.flatnonzero(truth == 1), np.flatnonzero(truth == 0)
    rng = np.random.default_rng(seed)
    keys = list(arrays)
    boots = np.empty((n_boot, len(keys), len(NAMES)))
    for b in tqdm(range(n_boot), desc="bootstrap"):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for k, key in enumerate(keys):
            boots[b, k] = _metrics(arrays[key][0][:, idx], arrays[key][1][:, idx], truth[idx])
    ordered = np.arange(len(truth))
    point = np.array([_metrics(arrays[key][0][:, ordered], arrays[key][1][:, ordered], truth) for key in keys])
    return keys, point, boots


def difference(point, boots, a, b, metric):
    diff = boots[:, a, metric] - boots[:, b, metric]
    diff = diff[~np.isnan(diff)]
    if not len(diff):
        return np.nan, np.nan, np.nan, np.nan
    low, high = np.percentile(diff, [2.5, 97.5])
    p = 2 * min((diff <= 0).sum() + 1, (diff >= 0).sum() + 1) / (len(diff) + 1)
    return point[a, metric] - point[b, metric], low, high, min(p, 1.0)


def against_threshold(point, boots, a, metric, threshold):
    values = boots[:, a, metric]
    values = values[~np.isnan(values)]
    if not len(values):
        return point[a, metric], np.nan
    return point[a, metric], ((values <= threshold).sum() + 1) / (len(values) + 1)


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)
    valid = np.flatnonzero(~np.isnan(p_values))
    running = 0.0
    for rank, index in enumerate(valid[np.argsort(p_values[valid])]):
        running = max(running, (len(valid) - rank) * p_values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted
