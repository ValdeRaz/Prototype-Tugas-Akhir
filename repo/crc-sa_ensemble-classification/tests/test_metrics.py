import numpy as np
from sklearn import metrics as sk

from src.metrics.full import METRICS, all_metrics


def reference(t, p, s):
    tn, fp, fn, tp = sk.confusion_matrix(t, p).ravel()
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    fpr, fnr = fp / (fp + tn), fn / (fn + tp)
    k = int(t.sum())
    top = np.argsort(-s, kind="stable")[:k]
    return {
        "Accuracy": sk.accuracy_score(t, p),
        "Balanced Accuracy": sk.balanced_accuracy_score(t, p),
        "Recall": sk.recall_score(t, p, zero_division=0),
        "Precision": sk.precision_score(t, p, zero_division=0),
        "F1": sk.f1_score(t, p, zero_division=0),
        "PR-AUC": sk.average_precision_score(t, s),
        "ROC-AUC": sk.roc_auc_score(t, s),
        "Specificity": specificity,
        "NPV": tn / (tn + fn) if tn + fn else np.nan,
        "F2": sk.fbeta_score(t, p, beta=2, zero_division=0),
        "F0.5": sk.fbeta_score(t, p, beta=0.5, zero_division=0),
        "FPR": fpr,
        "FNR": fnr,
        "FDR": fp / (fp + tp) if fp + tp else np.nan,
        "MCC": sk.matthews_corrcoef(t, p),
        "Cohen Kappa": sk.cohen_kappa_score(t, p),
        "Youden J": recall + specificity - 1,
        "G-Mean": np.sqrt(recall * specificity),
        "Jaccard": sk.jaccard_score(t, p, zero_division=0),
        "LR+": recall / fpr if fpr else np.nan,
        "LR-": fnr / specificity if specificity else np.nan,
        "Brier Score": sk.brier_score_loss(t, s),
        "Log Loss": sk.log_loss(t, s, labels=[0, 1]),
        "Predicted Positive Rate": (tp + fp) / len(t),
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


def check():
    rng = np.random.default_rng(0)
    for trial in range(200):
        n = int(rng.integers(20, 90))
        t = (rng.random(n) < 0.25).astype(int)
        t[:2] = [0, 1]
        s = rng.random(n)
        if trial % 2:
            s = np.round(s * 4) / 4
        p = (s >= rng.uniform(0.2, 0.7)).astype(int)
        got, want = all_metrics(t, p, s), reference(t, p, s)
        for name, value in want.items():
            assert np.isclose(got[name], value, equal_nan=True), (trial, name, got[name], value)
        fpr_curve, tpr_curve, _ = sk.roc_curve(t, s, drop_intermediate=False)
        assert np.isclose(got["Sensitivity at 90% Specificity"], tpr_curve[fpr_curve <= 0.1 + 1e-9].max())
        assert np.isclose(got["Markedness"], got["Precision"] + got["NPV"] - 1, equal_nan=True)
        assert np.isclose(got["Fowlkes-Mallows"], np.sqrt(got["Precision"] * got["Recall"]))
        if trial % 2 == 0:
            top = np.argsort(-s)[: int(t.sum())]
            assert np.isclose(got["Precision at k"], t[top].mean())
        edges = np.minimum((s * 10).astype(int), 9)
        ece = sum(
            (edges == b).sum() / n * abs(t[edges == b].mean() - s[edges == b].mean()) for b in range(10) if (edges == b).any()
        )
        assert np.isclose(got["ECE"], ece)
    assert len(METRICS) >= 30, len(METRICS)
    print(f"{len(METRICS)} metrics match scikit-learn on 200 random cases")


if __name__ == "__main__":
    check()
