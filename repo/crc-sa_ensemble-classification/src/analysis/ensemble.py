import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ..pipeline.nested_report import metric_tables
from .compare import paired_table
from .load import save

FIXED_THRESHOLD = 0.5


def _f1(y, label):
    tp = int(((label == 1) & (y == 1)).sum())
    denom = 2 * tp + int(((label == 1) & (y == 0)).sum()) + int(((label == 0) & (y == 1)).sum())
    return 2 * tp / denom if denom else 0.0


def _recall(y, label):
    return float(label[y == 1].mean())


def inputs(data, scheme):
    frame = data.predictions
    for name, context in data.contexts.items():
        result = data.results[f"{name}/{scheme}"]
        models = result["models"]
        part = frame[(frame["context"] == name) & (frame["scheme"] == scheme)]
        eval_ids = list(context["X_eval"].index)
        P_eval = np.column_stack([part[part["method"] == m].set_index("sample").loc[eval_ids, "y_score"] for m in models])
        item = {"context": name, "rep": context["rep"], "fold": context["fold"], "eval_ids": eval_ids,
                "y_eval": context["y_eval"].to_numpy(), "y_train": context["y_train"].to_numpy(),
                "P_train": np.column_stack([result["units"][m]["oof_proba"] for m in models]),
                "P_eval": P_eval, "weights": result["weights"], "threshold": result["threshold"]}
        stored = item["P_train"] @ item["weights"] >= item["threshold"]
        assert abs(_f1(item["y_train"], stored.astype(int)) - result["ensemble_inner_f1"]) < 1e-9, name
        weighted = part[part["method"] == "WeightedEnsemble"].set_index("sample").loc[eval_ids, "y_score"].to_numpy()
        assert np.allclose(P_eval @ item["weights"], weighted), name
        yield item


def best_threshold(scores, y, thresholds):
    return thresholds[int(np.argmax([_f1(y, (scores >= t).astype(int)) for t in thresholds]))]


def weight_grid(models, step, cap):
    units, limit = round(1 / step), round(cap / step)
    return [np.array(w) * step for w in itertools.product(range(limit + 1), repeat=models) if sum(w) == units]


def variants(item, cfg, ensemble_cfg, seed):
    thresholds = np.array(ensemble_cfg["thresholds"])
    fine = np.round(np.arange(cfg["threshold_step"], 1, cfg["threshold_step"]), 4)
    P, y, w = item["P_train"], item["y_train"], item["weights"]
    out = {}

    uniform = np.full(P.shape[1], 1 / P.shape[1])
    out["UniformWeightsTunedThreshold"] = (item["P_eval"] @ uniform, best_threshold(P @ uniform, y, thresholds))
    out["LearnedWeightsFixedThreshold"] = (item["P_eval"] @ w, FIXED_THRESHOLD)

    grid = weight_grid(P.shape[1], cfg["weight_grid_step"], ensemble_cfg["max_cap"])
    best, g, t = -1.0, None, None
    for candidate in grid:
        for threshold in thresholds:
            f1 = _f1(y, (P @ candidate >= threshold).astype(int))
            if f1 > best:
                best, g, t = f1, candidate, threshold
    out["GridSearchWeights"] = (item["P_eval"] @ g, t)

    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    stacker = LogisticRegression(max_iter=1000)
    inner = cross_val_predict(stacker, P, y, cv=folds, method="predict_proba")[:, 1]
    out["LogisticStacking"] = (stacker.fit(P, y).predict_proba(item["P_eval"])[:, 1], best_threshold(inner, y, thresholds))

    inner = P @ w
    for target in cfg["recall_targets"]:
        reached = [t for t in fine if _recall(y, (inner >= t).astype(int)) >= target]
        out[f"RecallTarget{target}"] = (item["P_eval"] @ w, max(reached) if reached else fine.min())
    return out


def build_variants(data, cfg):
    rows, weights = [], []
    for scheme in data.schemes:
        for item in inputs(data, scheme):
            for name, (score, threshold) in variants(item, cfg, data.cfg["ensemble"], data.cfg["seed"] + item["rep"]).items():
                rows.append(pd.DataFrame({
                    "context": item["context"], "rep": item["rep"], "fold": item["fold"], "scheme": scheme, "method": name,
                    "sample": item["eval_ids"], "y_true": item["y_eval"], "y_score": score,
                    "y_pred": (score >= threshold).astype(int), "threshold": threshold}))
            weights.append({"Scheme": scheme, "Context": item["context"], **dict(zip(data.models, item["weights"])),
                            "Threshold": item["threshold"]})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(weights)


def weight_summary(weights, cap):
    rows = []
    for (scheme), part in weights.groupby("Scheme"):
        for model in [c for c in part.columns if c not in ("Scheme", "Context", "Threshold")]:
            rows.append({"Scheme": scheme, "Model": model, "Mean": part[model].mean(), "Std": part[model].std(),
                         "Min": part[model].min(), "Max": part[model].max(),
                         "Folds At Cap": int((part[model] >= cap - 1e-9).sum()), "Folds": len(part)})
    counts = weights.groupby(["Scheme", "Threshold"]).size().rename("Folds").reset_index()
    return pd.DataFrame(rows).round(4), counts


def run(data, cfg, significance):
    new, weights = build_variants(data, cfg)
    ensembles = ["MajorityVoting", "SoftVoting", "WeightedEnsemble"]
    existing = data.predictions[data.predictions["method"].isin(ensembles)]
    combined = pd.concat([existing, new.drop(columns="threshold")], ignore_index=True)
    combined.to_csv(data.run.inferences / "ensemble_variants.csv", index=False, encoding="utf-8")
    n_boot = data.cfg["report"]["n_boot"]
    _, _, full = metric_tables(combined, n_boot, data.cfg["seed"])
    save(data, "ensemble_variants_metrics", full)
    pairs = [("variant_vs_weighted_ensemble", (s, v), (s, "WeightedEnsemble"))
             for s in data.schemes for v in new["method"].unique()]
    pairs += [("weighted_ensemble_vs_soft_voting", (s, "WeightedEnsemble"), (s, "SoftVoting")) for s in data.schemes]
    save(data, "ensemble_variants_tests",
         paired_table(combined, pairs, cfg["comparison_metrics"], significance["n_boot"], significance["seed"], significance["alpha"]))
    summary, thresholds = weight_summary(weights, data.cfg["ensemble"]["max_cap"])
    save(data, "ensemble_weights_summary", summary)
    save(data, "ensemble_threshold_counts", thresholds)
    save(data, "ensemble_weights_by_fold", weights.round(4))
