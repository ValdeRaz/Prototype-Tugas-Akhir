"""Legitimacy checks of a finished grouped nested run without retraining.

Inference with the saved fitted models, recomputation of ensembles and metrics from stored predictions, and fold and
leakage checks. Writes results/analyses/<run id>/verification.csv (one row per check, status pass or fail).
"""
import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import MinMaxScaler

from .analysis.load import load_run, save
from .config import load_paths

TOLERANCE = 1e-6  # joblib files below are the project's own run outputs under models/, not external input
METRICS = {
    "Balanced Accuracy": lambda y, p, s: balanced_accuracy_score(y, p),
    "Recall": lambda y, p, s: recall_score(y, p, zero_division=0),
    "Precision": lambda y, p, s: precision_score(y, p, zero_division=0),
    "F1": lambda y, p, s: f1_score(y, p, zero_division=0),
    "PR-AUC": lambda y, p, s: average_precision_score(y, s),
    "ROC-AUC": lambda y, p, s: roc_auc_score(y, s),
}


class Report:
    def __init__(self):
        self.rows = []

    def add(self, group, check, ok, detail):
        self.rows.append({"Group": group, "Check": check, "Status": "pass" if ok else "fail", "Detail": detail})
        print(f"[{'pass' if ok else 'FAIL'}] {group}: {check} ({detail})")


def stored(frame, name, scheme, method, ids):
    part = frame[(frame["context"] == name) & (frame["scheme"] == scheme) & (frame["method"] == method)].set_index("sample")
    return part.loc[ids, "y_score"].to_numpy(), part.loc[ids, "y_pred"].to_numpy()


def check_data(data, paths, report):
    frame = pd.read_csv(paths.datasets / data.cfg["data"]["file"], index_col=0, usecols=[0, 1, 2, 3])
    table = pd.read_csv(paths.datasets / "gse21510/sample_table.csv", index_col=0)
    expected = table.loc[frame.index, "metastasis"].map({"metastatic recurrence": 1, "none": 0})
    report.add("data", "labels equal the GEO metastasis field", (expected == frame["recurrence"]).all() and expected.notna().all(),
               f"{len(frame)} specimens, {int(frame['recurrence'].sum())} recurrences")
    report.add("data", "one specimen per patient", frame["patient"].is_unique, f"{frame['patient'].nunique()} patients")
    report.add("data", "only cancer LCM specimens", table.loc[frame.index, "tissue"].eq("cancer, LCM").all(), "tissue field")
    return frame


def check_folds(data, frame, report):
    patients = frame["patient"]
    for rep in range(data.cfg["nested"]["repeats"]):
        contexts = [c for c in data.contexts.values() if c["rep"] == rep]
        evaluated = [i for c in contexts for i in c["X_eval"].index]
        report.add("folds", f"repeat {rep}: every specimen evaluated exactly once",
                   sorted(evaluated) == sorted(frame.index), f"{len(evaluated)} evaluations")
    overlap = max(len(set(patients[c["X_train"].index]) & set(patients[c["X_eval"].index])) for c in data.contexts.values())
    report.add("folds", "no patient on both sides of a split", overlap == 0, f"largest overlap {overlap}")
    positives = [int(c["y_eval"].sum()) for c in data.contexts.values()]
    report.add("folds", "every evaluation fold holds recurrences", min(positives) > 0, f"{min(positives)} to {max(positives)} per fold")


def check_candidates(data, paths, report):
    frame = pd.read_csv(paths.datasets / data.cfg["data"]["file"], index_col=0)
    X = frame.drop(columns=[data.cfg["data"]["target"], *data.cfg["data"]["drop"]])
    k = data.cfg["preprocess"]["top_variance_k"]
    same, differs = 0, 0
    for context in data.contexts.values():
        train = X.loc[context["X_train"].index]
        scaled = MinMaxScaler().fit_transform(train)
        top = set(train.columns[np.argsort(-scaled.var(axis=0, ddof=1), kind="stable")[:k]])
        same += top == set(context["X_train"].columns)
        everything = MinMaxScaler().fit_transform(X)
        differs += set(X.columns[np.argsort(-everything.var(axis=0, ddof=1), kind="stable")[:k]]) != top
    report.add("leakage", "candidate probes recomputed from training rows only equal the stored candidates", same == len(data.contexts),
               f"{same} of {len(data.contexts)} folds")
    report.add("leakage", "candidates from all rows would differ (the check has power)", differs == len(data.contexts),
               f"{differs} of {len(data.contexts)} folds")
    inside = all(set(data.results[f"{n}/{s}"]["units"][m]["features"]) <= set(c["X_train"].columns)
                 for n, c in data.contexts.items() for s in data.schemes for m in data.models)
    report.add("leakage", "every SA subset lies inside its fold's candidates", inside, f"{len(data.contexts) * 9} subsets")


def check_scaler(fitted, X_train, X_eval):
    scale = fitted.named_steps["scale"]
    train_ok = np.allclose(scale.data_min_, X_train.min().to_numpy()) and np.allclose(scale.data_max_, X_train.max().to_numpy())
    joint = pd.concat([X_train, X_eval])
    with_eval = np.allclose(scale.data_min_, joint.min().to_numpy()) and np.allclose(scale.data_max_, joint.max().to_numpy())
    return train_ok, with_eval


def check_inference(data, report):
    folder = data.run.models / "fitted"
    gaps, labels, scalers, eval_leaks = [], 0, 0, 0
    for name, context in data.contexts.items():
        ids = list(context["X_eval"].index)
        for scheme in data.schemes:
            for model in data.models:
                saved = joblib.load(folder / f"{name}__{scheme}__{model}.joblib")
                X_train, X_eval = context["X_train"][saved["features"]], context["X_eval"][saved["features"]]
                score, label = stored(data.predictions, name, scheme, model, ids)
                gaps.append(np.abs(saved["fitted"].predict_proba(X_eval)[:, 1] - score).max())
                labels += (saved["fitted"].predict(X_eval) != label).sum()
                train_ok, with_eval = check_scaler(saved["fitted"], X_train, X_eval)
                scalers += train_ok
                eval_leaks += with_eval and not train_ok
    report.add("inference", "saved SA classifiers reproduce the stored scores", max(gaps) < TOLERANCE, f"largest gap {max(gaps):.2e} over {len(gaps)} models")
    report.add("inference", "saved SA classifiers reproduce the stored labels", labels == 0, f"{labels} differing labels")
    report.add("leakage", "every SA pipeline scaler holds training-row minima and maxima", scalers == len(gaps) and eval_leaks == 0,
               f"{scalers} of {len(gaps)}")

    gaps, labels = [], 0
    for name, context in data.contexts.items():
        ids = list(context["X_eval"].index)
        fits = joblib.load(folder / f"{name}__baselines.joblib")["fits"]
        for method, fit in fits.items():
            X_eval = context["stage_eval"].reshape(-1, 1) if method == "StageOnly" else context["X_eval"][fit["columns"]]
            score, label = stored(data.predictions, name, "-", method, ids)
            gaps.append(np.abs(fit["fitted"].predict_proba(X_eval)[:, 1] - score).max())
            labels += (fit["fitted"].predict(X_eval) != label).sum()
    report.add("inference", "saved baselines reproduce the stored scores and labels", max(gaps) < TOLERANCE and labels == 0,
               f"largest gap {max(gaps):.2e}, {labels} differing labels over {len(gaps)} models")


def check_ensembles(data, report):
    worst, flips = 0.0, 0
    for name, context in data.contexts.items():
        ids = list(context["X_eval"].index)
        for scheme in data.schemes:
            result = data.results[f"{name}/{scheme}"]
            scores = np.column_stack([stored(data.predictions, name, scheme, m, ids)[0] for m in result["models"]])
            hard = np.column_stack([stored(data.predictions, name, scheme, m, ids)[1] for m in result["models"]])
            expected = {"WeightedEnsemble": (scores @ result["weights"], scores @ result["weights"] >= result["threshold"]),
                        "SoftVoting": (scores.mean(axis=1), scores.mean(axis=1) >= 0.5),
                        "MajorityVoting": (hard.mean(axis=1), hard.mean(axis=1) >= 0.5)}
            for method, (score, label) in expected.items():
                s, l = stored(data.predictions, name, scheme, method, ids)
                worst = max(worst, np.abs(score - s).max())
                flips += (label.astype(int) != l).sum()
            weights = result["weights"]
            assert abs(weights.sum() - 1) < 1e-9 and weights.max() <= data.cfg["ensemble"]["max_cap"] + 1e-9
    report.add("inference", "ensembles recomputed from stored member scores, weights and thresholds", worst < TOLERANCE and flips == 0,
               f"largest gap {worst:.2e}, {flips} differing labels; weights sum to 1 and respect the cap")


def check_filters(paths, filters_id, main, report):
    data = load_run(paths, filters_id)
    same = all(list(data.contexts[n]["X_eval"].index) == list(c["X_eval"].index) for n, c in main.contexts.items())
    report.add("folds", "filters run uses the same folds as the main run", same, filters_id)
    gaps, labels = [], 0
    for name, context in data.contexts.items():
        ids = list(context["X_eval"].index)
        result = data.results[f"{name}/filters"]
        for method, fit in result["fits"].items():
            X_eval = context["X_eval"][fit["columns"]]
            score, label = stored(data.predictions, name, "-", method, ids)
            gaps.append(np.abs(fit["fitted"].predict_proba(X_eval)[:, 1] - score).max())
            labels += (fit["fitted"].predict(X_eval) != label).sum()
    report.add("inference", "saved filter-run models reproduce the stored scores and labels", max(gaps) < TOLERANCE and labels == 0,
               f"largest gap {max(gaps):.2e}, {labels} differing labels over {len(gaps)} models")
    return data


def recompute(predictions):
    rows = []
    for (scheme, method), part in predictions.groupby(["scheme", "method"], sort=False):
        values = {name: [] for name in METRICS}
        for _, rep in part.groupby("rep"):
            for name, metric in METRICS.items():
                values[name].append(metric(rep["y_true"], rep["y_pred"], rep["y_score"]))
        rows.append({"Scheme": scheme, "Method": method, **{k: np.mean(v) for k, v in values.items()}})
    return pd.DataFrame(rows)


def check_metrics(label, predictions, table, report, scheme_column="Scheme"):
    once = predictions.groupby(["scheme", "method", "rep"])["sample"].agg(lambda s: s.is_unique and len(s) == 84).all()
    report.add("metrics", f"{label}: one prediction per specimen, method and repeat", bool(once), f"{predictions['method'].nunique()} methods")
    mine = recompute(predictions).merge(table, on=["Scheme", "Method"], suffixes=("", " stored"))
    worst = max(np.abs(mine[name] - mine[f"{name} stored"]).max() for name in METRICS)
    report.add("metrics", f"{label}: six metrics recomputed with scikit-learn equal the stored table", worst < 1e-3 and len(mine) == len(table),
               f"{len(mine)} methods, largest difference {worst:.1e} (tables round to 4 decimals)")


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="legitimacy checks of a finished grouped nested run, no retraining")
    parser.add_argument("--paths", default="config/paths.json")
    parser.add_argument("--run", required=True)
    parser.add_argument("--filters", required=True)
    args = parser.parse_args()
    paths = load_paths(args.paths)
    data = load_run(paths, args.run)
    report = Report()

    frame = check_data(data, paths, report)
    check_folds(data, frame, report)
    check_candidates(data, paths, report)
    check_inference(data, report)
    check_ensembles(data, report)
    filters = check_filters(paths, args.filters, data, report)

    truth = frame["recurrence"]
    report.add("data", "stored y_true equals the dataset label", (data.predictions["y_true"].to_numpy() == truth.loc[data.predictions["sample"]].to_numpy()).all(),
               f"{len(data.predictions)} prediction rows")
    check_metrics("main run", data.predictions, pd.read_csv(data.run.metrics / "full_metrics.csv"), report)
    check_metrics("filters run", filters.predictions, pd.read_csv(filters.run.metrics / "full_metrics.csv"), report)
    planned = pd.read_csv(data.run.inferences / "planned_predictions.csv")
    check_metrics("planned experiments", planned, pd.read_csv(data.run.analyses / "planned_metrics.csv"), report)

    confusion = pd.read_csv(data.run.analyses / "confusion_matrices.csv")
    counts = data.predictions.assign(TP=lambda f: (f.y_true == 1) & (f.y_pred == 1), FP=lambda f: (f.y_true == 0) & (f.y_pred == 1),
                                     TN=lambda f: (f.y_true == 0) & (f.y_pred == 0), FN=lambda f: (f.y_true == 1) & (f.y_pred == 0))
    mean = counts.groupby(["scheme", "method", "rep"])[["TP", "FP", "TN", "FN"]].sum().groupby(level=[0, 1]).mean().round(2).reset_index()
    merged = mean.merge(confusion, left_on=["scheme", "method"], right_on=["Scheme", "Method"], suffixes=("", " stored"))
    worst = max(np.abs(merged[c] - merged[f"{c} stored"]).max() for c in ("TP", "FP", "TN", "FN"))
    report.add("metrics", "confusion counts recomputed equal the stored table", worst < 0.011 and len(merged) == len(confusion),
               f"{len(merged)} methods, largest difference {worst:.2f}")

    table = pd.DataFrame(report.rows)
    save(data, "verification", table)
    print(f"{(table['Status'] == 'pass').sum()} of {len(table)} checks pass")


if __name__ == "__main__":
    main()
