import numpy as np
import pandas as pd

from ..metrics.full import all_metrics, rank_curve
from .load import KEY, save


def _arrays(part):
    return part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part["y_score"].to_numpy()


def calibration(data, bins):
    rows = []
    for (scheme, method), part in data.predictions.groupby(KEY, sort=False):
        _, _, s = _arrays(part)
        t = part["y_true"].to_numpy()
        index = np.minimum((s * bins).astype(int), bins - 1)
        for b in range(bins):
            chosen = index == b
            rows.append({
                "Scheme": scheme, "Method": method, "Bin": f"{b / bins:.1f} to {(b + 1) / bins:.1f}",
                "N": int(chosen.sum()),
                "Mean Score": s[chosen].mean() if chosen.any() else np.nan,
                "Observed Rate": t[chosen].mean() if chosen.any() else np.nan,
            })
    save(data, "calibration", pd.DataFrame(rows).round(4))


def threshold_sweep(data, step):
    thresholds = np.round(np.arange(step, 1, step), 4)
    names = ["Balanced Accuracy", "Recall", "Specificity", "Precision", "F1"]
    rows = []
    for (scheme, method), part in data.predictions.groupby(KEY, sort=False):
        for threshold in thresholds:
            per_rep = []
            for _, rep in part.groupby("rep"):
                t, _, s = _arrays(rep)
                metrics = all_metrics(t, (s >= threshold).astype(int), s)
                per_rep.append([metrics[n] for n in names])
            rows.append({"Scheme": scheme, "Method": method, "Threshold": threshold,
                         **dict(zip(names, np.mean(per_rep, axis=0)))})
    save(data, "threshold_sweep", pd.DataFrame(rows).round(4))


def roc_pr_points(data, points):
    grid = np.linspace(0, 1, points)
    roc, pr = [], []
    for (scheme, method), part in data.predictions.groupby(KEY, sort=False):
        tprs, precisions = [], []
        for _, rep in part.groupby("rep"):
            t, _, s = _arrays(rep)
            n_pos, n_neg = t.sum(), len(t) - t.sum()
            tps, fps, _ = rank_curve(t, s)
            tprs.append(np.interp(grid, np.r_[0, fps / n_neg], np.r_[0, tps / n_pos]))
            recall, precision = tps / n_pos, tps / (tps + fps)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            at = np.searchsorted(recall, grid, side="left").clip(max=len(recall) - 1)
            precisions.append(np.where(grid <= recall[-1], envelope[at], 0.0))
        roc.append(pd.DataFrame({"Scheme": scheme, "Method": method, "FPR": grid, "TPR": np.mean(tprs, axis=0)}))
        pr.append(pd.DataFrame({"Scheme": scheme, "Method": method, "Recall": grid, "Precision": np.mean(precisions, axis=0)}))
    save(data, "roc_points", pd.concat(roc).round(4))
    save(data, "pr_points", pd.concat(pr).round(4))


def confusion_matrices(data):
    rows = []
    for (scheme, method), part in data.predictions.groupby(KEY, sort=False):
        counts = [all_metrics(*_arrays(rep)) for _, rep in part.groupby("rep")]
        rows.append({"Scheme": scheme, "Method": method,
                     **{name: np.mean([c[name] for c in counts]) for name in ("TP", "FP", "TN", "FN")}})
    save(data, "confusion_matrices", pd.DataFrame(rows).round(2))


def run(data, cfg):
    calibration(data, cfg["calibration_bins"])
    threshold_sweep(data, cfg["threshold_step"])
    roc_pr_points(data, cfg["curve_points"])
    confusion_matrices(data)
