"""Planned experiments of the submitted paper, run inside the folds of a finished grouped nested run.

Protocol comparison P1 to P4 (default or tuned classifier, with or without SA selection) and tree-level weighting of the
Random Forest. Inputs are the stored candidate probes, SA masks, tuned parameters and seeds; SA is not rerun.
"""
import numpy as np
import pandas as pd
from ikn_library.ensemble import EnsembleWeightProblem, tree_proba_matrix
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from ..ensemble import optimize_weights
from ..pipeline.nested_report import metric_tables
from ..selection import resolve_cooling
from ..train import make_pipeline
from .compare import paired_table
from .load import save

PROTOCOLS = {"P1": "P1: Baseline -> Default", "P2": "P2: Baseline -> Tuning", "P3": "P3: SA -> Default", "P4": "P4: SA -> Tuning"}
TREE = {"uniform": "Tree uniform, 0.5", "uniform_tuned": "Tree uniform, tuned threshold", "weighted": "Tree SA-weighted"}


def task_seed(data, context, kind):
    kinds = [*data.schemes, "baselines"]
    return data.cfg["seed"] + 1000 * context["rep"] + 100 * context["fold"] + 10 * kinds.index(kind)


def default_pipeline(data, model, seed):
    fixed = data.cfg["tuning"].get("fixed", {}).get(model, {})
    return make_pipeline(model, seed, data.cfg["preprocess"]["smote_k_neighbors"], **fixed)


def chosen_scheme(data):
    """Scheme with the highest mean inner CV F1 over classifiers and folds (training-side choice, as in the submitted paper)."""
    means = {s: np.mean([data.results[f"{name}/{s}"]["units"][m]["inner_cv"][0] for name in data.contexts for m in data.models])
             for s in data.schemes}
    return max(means, key=means.get), means


def rows(name, context, scheme, method, score, label):
    return pd.DataFrame({"context": name, "rep": context["rep"], "fold": context["fold"], "scheme": scheme, "method": method,
                         "sample": list(context["X_eval"].index), "y_true": context["y_eval"].to_numpy(), "y_score": score, "y_pred": label})


def stored(data, name, scheme, method, new_scheme, new_method):
    part = data.predictions[(data.predictions["context"] == name) & (data.predictions["scheme"] == scheme)
                            & (data.predictions["method"] == method)].copy()
    part["scheme"], part["method"] = new_scheme, new_method
    return part


def protocols(data, scheme):
    out = []
    for name, context in tqdm(data.contexts.items(), desc="protocols"):
        X, y, X_eval = context["X_train"], context["y_train"], context["X_eval"]
        for index, model in enumerate(data.models):
            features = data.results[f"{name}/{scheme}"]["units"][model]["features"]
            for key, columns, seed in (("P1", list(X.columns), task_seed(data, context, "baselines") + index),
                                       ("P3", features, task_seed(data, context, scheme) + index)):
                fitted = default_pipeline(data, model, seed).fit(X[columns], y)
                out.append(rows(name, context, "protocol", f"{PROTOCOLS[key]}/{model}",
                                fitted.predict_proba(X_eval[columns])[:, 1], fitted.predict(X_eval[columns])))
            out.append(stored(data, name, "-", f"NoSelection/{model}", "protocol", f"{PROTOCOLS['P2']}/{model}"))
            out.append(stored(data, name, scheme, model, "protocol", f"{PROTOCOLS['P4']}/{model}"))
    return pd.concat(out, ignore_index=True)


def tree_level(data, cfg):
    ens, sel = data.cfg["ensemble"], data.cfg["selection"]
    thresholds = ens["thresholds"]
    out, choices = [], []
    for scheme in data.schemes:
        cooling = resolve_cooling(sel["schemes"][scheme], ens["max_iters"], ens["initial_temperature"], ens["final_temperature"])
        for name, context in tqdm(data.contexts.items(), desc=f"tree {scheme}"):
            unit = data.results[f"{name}/{scheme}"]["units"]["RandomForest"]
            seed = task_seed(data, context, scheme)
            X, y = context["X_train"][unit["features"]], context["y_train"]
            X_eval = context["X_eval"][unit["features"]]
            opt, val = train_test_split(np.arange(len(y)), test_size=cfg["tree_val_size"], stratify=y, random_state=seed + 31)
            pipe = default_pipeline(data, "RandomForest", seed).set_params(**unit["best_params"]).fit(X.iloc[opt], y.iloc[opt])
            scale, forest = pipe.named_steps["scale"], pipe.named_steps["clf"]
            P_val = tree_proba_matrix(forest, scale.transform(X.iloc[val]))
            P_eval = tree_proba_matrix(forest, scale.transform(X_eval))
            y_val = y.iloc[val].to_numpy()

            best = None
            for threshold in thresholds:
                problem = EnsembleWeightProblem(P_val, y_val, metric="f1", threshold=threshold)
                weights = problem.weights(optimize_weights(problem, cooling, ens["max_iters"], ens["initial_temperature"], seed + 37))
                score = f1_score(y_val, (P_val @ weights >= threshold).astype(int), zero_division=0)
                if best is None or score > best[0]:
                    best = (score, threshold, weights)
            f1_val, threshold, weights = best
            uniform_val = P_val.mean(axis=1)
            uniform_threshold = thresholds[int(np.argmax([f1_score(y_val, (uniform_val >= t).astype(int), zero_division=0)
                                                          for t in thresholds]))]
            uniform = P_eval.mean(axis=1)
            out += [rows(name, context, scheme, TREE["uniform"], uniform, (uniform >= 0.5).astype(int)),
                    rows(name, context, scheme, TREE["uniform_tuned"], uniform, (uniform >= uniform_threshold).astype(int)),
                    rows(name, context, scheme, TREE["weighted"], P_eval @ weights, (P_eval @ weights >= threshold).astype(int))]
            choices.append({"Scheme": scheme, "Context": name, "Trees": P_val.shape[1], "Threshold": threshold,
                            "Uniform Threshold": uniform_threshold, "Validation F1": round(f1_val, 4),
                            "Max Weight": round(float(weights.max()), 4)})
    return pd.concat(out, ignore_index=True), pd.DataFrame(choices)


def run(data, cfg, significance):
    scheme, means = chosen_scheme(data)
    data.run.log.info("planned experiments: protocol scheme %s (mean inner CV F1 %s)", scheme, {k: round(v, 4) for k, v in means.items()})
    protocol = protocols(data, scheme)
    tree, choices = tree_level(data, cfg)
    reference = pd.concat([stored(data, name, s, "RandomForest", s, "RandomForest") for s in data.schemes for name in data.contexts],
                          ignore_index=True)
    combined = pd.concat([protocol, tree, reference], ignore_index=True)
    combined.to_csv(data.run.inferences / "planned_predictions.csv", index=False, encoding="utf-8")
    _, _, full = metric_tables(combined, data.cfg["report"]["n_boot"], data.cfg["seed"])
    full.insert(0, "Protocol Scheme", scheme)
    save(data, "planned_metrics", full)
    save(data, "tree_level_choices", choices)

    pairs = []
    for model in data.models:
        key = lambda p: ("protocol", f"{PROTOCOLS[p]}/{model}")
        pairs += [("protocol", key("P4"), key(p)) for p in ("P1", "P2", "P3")] + [("protocol", key("P3"), key("P1"))]
    for s in data.schemes:
        pairs += [("tree_level", (s, TREE["weighted"]), (s, TREE[k])) for k in ("uniform", "uniform_tuned")]
        pairs += [("tree_level", (s, TREE["weighted"]), (s, "RandomForest"))]
    save(data, "planned_tests",
         paired_table(combined, pairs, cfg["comparison_metrics"], significance["n_boot"], significance["seed"], significance["alpha"]))
