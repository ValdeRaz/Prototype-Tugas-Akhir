import numpy as np

COUNTS = ("TP", "FP", "TN", "FN")
SENSITIVITY_SPECIFICITY = 0.90
CALIBRATION_BINS = 10
LOG_LOSS_CLIP = np.finfo(float).eps


def _div(a, b):
    return a / b if b else np.nan


def _zero_div(a, b):
    return a / b if b else 0.0


def _fbeta(precision, recall, beta):
    denom = beta**2 * precision + recall
    return (1 + beta**2) * precision * recall / denom if denom else 0.0


def rank_curve(t, s):
    """True and false positive counts at every distinct score, scores descending."""
    order = np.argsort(-s, kind="stable")
    t_sorted, s_sorted = t[order], s[order]
    ends = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s) - 1]
    return np.cumsum(t_sorted)[ends], np.cumsum(1 - t_sorted)[ends], ends


def _ranking_metrics(t, s):
    n_pos = int(t.sum())
    n_neg = len(t) - n_pos
    if n_pos == 0 or n_neg == 0:
        return dict.fromkeys(("PR-AUC", "ROC-AUC", "Sensitivity at 90% Specificity", "Precision at k"), np.nan)
    tps, fps, ends = rank_curve(t, s)
    recall, precision = tps / n_pos, tps / (tps + fps)
    fpr = np.r_[0.0, fps / n_neg]
    tpr = np.r_[0.0, recall]
    group = np.searchsorted(ends, n_pos - 1)
    above = ends[group - 1] + 1 if group else 0
    tps_above = tps[group - 1] if group else 0
    group_size = ends[group] + 1 - above
    expected = tps_above + (n_pos - above) * (tps[group] - tps_above) / group_size
    return {
        "PR-AUC": float(np.sum(np.diff(np.r_[0.0, recall]) * precision)),
        "ROC-AUC": float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)),
        "Sensitivity at 90% Specificity": float(tpr[fpr <= 1 - SENSITIVITY_SPECIFICITY + 1e-9].max()),
        "Precision at k": float(expected / n_pos),
    }


def _calibration_error(t, s):
    bins = np.minimum((s * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    size = np.bincount(bins, minlength=CALIBRATION_BINS)
    mean_score = np.bincount(bins, weights=s, minlength=CALIBRATION_BINS)
    mean_true = np.bincount(bins, weights=t, minlength=CALIBRATION_BINS)
    return float(np.abs(mean_true - mean_score).sum() / len(t))


def all_metrics(t, p, s):
    t, p, s = (np.asarray(a) for a in (t, p, s))
    tp, fp = int(((p == 1) & (t == 1)).sum()), int(((p == 1) & (t == 0)).sum())
    tn, fn = int(((p == 0) & (t == 0)).sum()), int(((p == 0) & (t == 1)).sum())
    n = tp + fp + tn + fn
    recall, specificity = _zero_div(tp, tp + fn), _div(tn, tn + fp)
    precision, npv = _zero_div(tp, tp + fp), _div(tn, tn + fn)
    fpr, fnr = _div(fp, fp + tn), _div(fn, fn + tp)
    chance = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n**2
    clipped = np.clip(s, LOG_LOSS_CLIP, 1 - LOG_LOSS_CLIP)
    mcc_denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    lr_pos = _div(recall, fpr) if fpr else np.nan
    lr_neg = _div(fnr, specificity) if specificity else np.nan
    return {
        "Accuracy": (tp + tn) / n,
        "Balanced Accuracy": (recall + specificity) / 2,
        "Recall": recall,
        "Precision": precision,
        "F1": _fbeta(precision, recall, 1),
        **_ranking_metrics(t, s),
        "Specificity": specificity,
        "NPV": npv,
        "F2": _fbeta(precision, recall, 2),
        "F0.5": _fbeta(precision, recall, 0.5),
        "FPR": fpr,
        "FNR": fnr,
        "FDR": _div(fp, fp + tp),
        "FOR": _div(fn, fn + tn),
        "MCC": (tp * tn - fp * fn) / mcc_denom if mcc_denom else 0.0,
        "Cohen Kappa": ((tp + tn) / n - chance) / (1 - chance) if chance != 1 else np.nan,
        "Youden J": recall + specificity - 1,
        "Markedness": precision + npv - 1,
        "G-Mean": float(np.sqrt(recall * specificity)),
        "Fowlkes-Mallows": float(np.sqrt(precision * recall)),
        "Jaccard": _zero_div(tp, tp + fp + fn),
        "LR+": lr_pos,
        "LR-": lr_neg,
        "DOR": _div(tp * tn, fp * fn),
        "Brier Score": float(np.mean((s - t) ** 2)),
        "Log Loss": float(-np.mean(t * np.log(clipped) + (1 - t) * np.log(1 - clipped))),
        "ECE": _calibration_error(t, s),
        "Predicted Positive Rate": (tp + fp) / n,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


METRICS = tuple(all_metrics([0, 1], [0, 1], [0.0, 1.0]))
INTERVAL_METRICS = tuple(name for name in METRICS if name not in COUNTS)


def point_metrics(t, p, s):
    return {name: float(value) for name, value in all_metrics(t, p, s).items()}


def _interval(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if not len(values):
        return "-"
    low, high = np.percentile(values, [2.5, 97.5])
    return f"[{low:.4f}, {high:.4f}]"


def _rounded(value):
    return "-" if np.isnan(value) else round(float(value), 4)


def full_metrics(y_true, y_pred, y_score, n_boot, seed):
    t, p, s = (np.asarray(a) for a in (y_true, y_pred, y_score))
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(t == 1), np.flatnonzero(t == 0)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boots.append(all_metrics(t[idx], p[idx], s[idx]))
    point = all_metrics(t, p, s)
    row = {}
    for name in METRICS:
        row[name] = _rounded(point[name])
        if name in INTERVAL_METRICS:
            row[f"{name} 95% CI"] = _interval([b[name] for b in boots])
    return row


def repeated_metrics(frame, n_boot, seed):
    """Metrics averaged over CV repeats, with a patient-level bootstrap interval.

    frame has one row per sample and repeat: sample, rep, y_true, y_pred, y_score.
    Each bootstrap draw resamples samples within class and averages the metric over repeats.
    A metric undefined in any repeat is undefined for the average.
    """
    by_rep = [g.set_index("sample") for _, g in frame.groupby("rep")]
    truth = by_rep[0]["y_true"]
    pos, neg = truth.index[truth == 1].to_numpy(), truth.index[truth == 0].to_numpy()

    def averaged(ids):
        rows = [all_metrics(*(g.loc[ids, c].to_numpy() for c in ("y_true", "y_pred", "y_score"))) for g in by_rep]
        return {name: float(np.mean([r[name] for r in rows])) for name in METRICS}

    rng = np.random.default_rng(seed)
    boots = [averaged(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])) for _ in range(n_boot)]
    point = averaged(truth.index.to_numpy())
    row = {}
    for name in METRICS:
        row[name] = _rounded(point[name])
        if name in INTERVAL_METRICS:
            row[f"{name} 95% CI"] = _interval([b[name] for b in boots])
    return row
