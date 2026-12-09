import numpy as np
import pandas as pd
from scipy import stats

from .folds import TABLE_KEY, fold_table
from .load import save


def _units(data):
    for name, context in data.contexts.items():
        for scheme in data.schemes:
            result = data.results[f"{name}/{scheme}"]
            for model in data.models:
                yield name, context, scheme, model, result["units"][model]


def objective_gap(data):
    alpha, rows = data.cfg["selection"]["alpha"], []
    folds = fold_table(data, ["Balanced Accuracy", "F1"]).set_index(["Scheme", "Method", "Context"])
    for name, context, scheme, model, unit in _units(data):
        n_candidates = context["X_train"].shape[1]
        inner_score = 1 - (unit["fitness"] - (1 - alpha) * len(unit["features"]) / n_candidates) / alpha
        outer = folds.loc[(scheme, model, name)]
        rows.append({"Scheme": scheme, "Model": model, "Context": name, "Inner SA Balanced Accuracy": inner_score,
                     "Outer Balanced Accuracy": outer["Balanced Accuracy"], "Inner CV F1": unit["inner_cv"][0],
                     "Outer F1": outer["F1"]})
    table = pd.DataFrame(rows)
    summary = table.groupby(["Scheme", "Model"], sort=False).mean(numeric_only=True)
    summary["Balanced Accuracy Gap"] = summary["Inner SA Balanced Accuracy"] - summary["Outer Balanced Accuracy"]
    summary["F1 Gap"] = summary["Inner CV F1"] - summary["Outer F1"]
    return table.round(4), summary.reset_index().round(4)


def against_baselines(data):
    folds = fold_table(data, ["Balanced Accuracy"]).pivot_table(
        index="Context", columns=TABLE_KEY, values="Balanced Accuracy", sort=False)
    rows = []
    for scheme in data.schemes:
        for model in data.models:
            for reference in ("NoSelection", "RandomMask"):
                diff = (folds[(scheme, model)] - folds[("-", f"{reference}/{model}")]).to_numpy()
                p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
                rows.append({"Scheme": scheme, "Model": model, "Reference": reference, "Mean Difference": diff.mean(),
                             "Std": diff.std(ddof=1), "SA Better": int((diff > 0).sum()), "Tied": int((diff == 0).sum()),
                             "SA Worse": int((diff < 0).sum()), "p": p})
    return pd.DataFrame(rows).round(4)


def probe_frequency(data, cfg):
    columns = [(s, m) for s in data.schemes for m in data.models]
    counts = pd.DataFrame(0, index=sorted({c for ctx in data.contexts.values() for c in ctx["X_train"].columns}),
                          columns=[f"{s} {m}" for s, m in columns])
    candidate_folds = pd.Series(0, index=counts.index)
    for context in data.contexts.values():
        candidate_folds[list(context["X_train"].columns)] += 1
    for _, _, scheme, model, unit in _units(data):
        counts.loc[unit["features"], f"{scheme} {model}"] += 1
    counts["Total Selections"] = counts.sum(axis=1)
    counts["Folds As Candidate"] = candidate_folds
    counts = counts[counts["Total Selections"] > 0].sort_values("Total Selections", ascending=False)
    histogram = counts.drop(columns=["Total Selections", "Folds As Candidate"]).stack().groupby(level=1).value_counts()
    histogram = histogram.rename("Probes").reset_index().rename(columns={"level_1": "Scheme Model", "": "Folds Selected"})
    top = pd.read_csv(data.paths.datasets / cfg["top_table"], sep="\t", index_col=0)[["Gene.symbol", "Gene.title"]]
    annotated = counts.head(cfg["top_probes"]).join(top).rename(columns={"Gene.symbol": "Gene Symbol", "Gene.title": "Gene Title"})
    return counts.reset_index(names="Probe"), annotated.reset_index(names="Probe")[
        ["Probe", "Gene Symbol", "Gene Title", "Total Selections", "Folds As Candidate"]], histogram


def limma_overlap(data, cfg):
    top = pd.read_csv(data.paths.datasets / cfg["top_table"], sep="\t", index_col=0)
    ranked = top["P.Value"].rank(method="first")
    rows = []
    for _, context, scheme, model, unit in _units(data):
        candidates, selected = list(context["X_train"].columns), unit["features"]
        for k in cfg["limma_top_k"]:
            in_top = lambda probes: int((ranked.reindex(probes) <= k).sum())
            n_top_candidates, n_top_selected = in_top(candidates), in_top(selected)
            rows.append({"Scheme": scheme, "Model": model, "Top K": k, "Candidates": len(candidates),
                         "Selected": len(selected), "Candidates In Top K": n_top_candidates,
                         "Selected In Top K": n_top_selected,
                         "p": stats.hypergeom.sf(n_top_selected - 1, len(candidates), n_top_candidates, len(selected))})
    table = pd.DataFrame(rows)
    table["Enrichment"] = (table["Selected In Top K"] / table["Selected"]) / (table["Candidates In Top K"] / table["Candidates"])
    summary = table.groupby(["Scheme", "Model", "Top K"], sort=False).agg(
        **{"Mean Candidates In Top K": ("Candidates In Top K", "mean"), "Mean Selected In Top K": ("Selected In Top K", "mean"),
           "Mean Enrichment": ("Enrichment", "mean"), "Folds With p Below 0.05": ("p", lambda s: int((s < 0.05).sum())),
           "Folds": ("p", "size")})
    return summary.reset_index().round(4)


def parameter_distribution(data):
    rows = [{"Scheme": scheme, "Model": model, "Parameter": key, "Value": str(value)}
            for _, _, scheme, model, unit in _units(data) for key, value in unit["best_params"].items()]
    counts = pd.DataFrame(rows).groupby(["Scheme", "Model", "Parameter", "Value"]).size().rename("Folds")
    return counts.reset_index()


def run(data, cfg):
    by_fold, summary = objective_gap(data)
    save(data, "objective_gap_by_fold", by_fold)
    save(data, "objective_gap", summary)
    save(data, "selection_against_baselines", against_baselines(data))
    frequency, annotated, histogram = probe_frequency(data, cfg)
    save(data, "probe_selection_frequency", frequency)
    save(data, "probe_top_annotated", annotated)
    save(data, "probe_selection_histogram", histogram)
    save(data, "limma_overlap", limma_overlap(data, cfg))
    save(data, "tuned_parameter_distribution", parameter_distribution(data))
