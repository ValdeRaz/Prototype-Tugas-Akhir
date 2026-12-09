import numpy as np
import pandas as pd

from ..metrics import NAMES, against_threshold, difference, holm, paired_bootstrap


def load_arrays(predictions):
    samples = np.sort(predictions["sample"].unique())
    arrays, truth = {}, None
    for key, part in predictions.groupby(["scheme", "method"]):
        pred = part.pivot(index="rep", columns="sample", values="y_pred")[samples].to_numpy()
        score = part.pivot(index="rep", columns="sample", values="y_score")[samples].to_numpy()
        arrays[key] = (pred, score)
        if truth is None:
            truth = part.drop_duplicates("sample").set_index("sample").loc[samples, "y_true"].to_numpy()
    return arrays, truth


def build_pairs(keys, cfg):
    schemes = sorted({scheme for scheme, _ in keys if scheme != "-"})
    ensembles = [cfg["weighted_ensemble"], *cfg["voting"]]
    classifiers = [method for scheme, method in keys if scheme == schemes[0] and method not in ensembles]
    pairs = []
    for family in cfg["families"]:
        if family == "ensemble_vs_voting":
            pairs += [(family, (s, cfg["weighted_ensemble"]), (s, ref)) for s in schemes for ref in cfg["voting"]]
        elif family == "selection_vs_none":
            pairs += [(family, (s, m), ("-", f"{ref}/{m}")) for s in schemes for m in classifiers
                      for ref in ("NoSelection", "RandomMask")]
        elif family == "against_simple_baselines":
            pairs += [(family, (s, m), ("-", ref)) for s in schemes for m in classifiers + ensembles
                      for ref in cfg["simple_baselines"]]
    return pairs


def label(key):
    return key[1] if key[0] == "-" else f"{key[0]} {key[1]}"


def significance_table(predictions, cfg):
    arrays, truth = load_arrays(predictions)
    keys, point, boots = paired_bootstrap(arrays, truth, cfg["n_boot"], cfg["seed"])
    index = {key: i for i, key in enumerate(keys)}
    rows = []
    for family, a, b in build_pairs(keys, cfg):
        for metric, name in enumerate(NAMES):
            est, low, high, p = difference(point, boots, index[a], index[b], metric)
            rows.append({"Family": family, "A": label(a), "B": label(b), "Metric": name, "Difference (A - B)": est,
                         "CI Low": low, "CI High": high, "p": p})
    if "versus_chance" in cfg["families"]:
        chance = {
            "Balanced Accuracy": (NAMES.index("Balanced Accuracy"), 0.5, "chance 0.5"),
            "PR-AUC": (NAMES.index("PR-AUC"), truth.mean(), f"prevalence {truth.mean():.3f}"),
        }
        for name, (metric, threshold, reference) in chance.items():
            for key in keys:
                est, p = against_threshold(point, boots, index[key], metric, threshold)
                rows.append({"Family": "versus_chance", "A": label(key), "B": reference, "Metric": name,
                             "Difference (A - B)": est - threshold, "CI Low": np.nan, "CI High": np.nan, "p": p})
    table = pd.DataFrame(rows)
    table["p (Holm)"] = np.nan
    for _, group in table.groupby(["Family", "Metric"]):
        table.loc[group.index, "p (Holm)"] = holm(group["p"].to_numpy())
    table["Primary"] = np.where(table["Metric"] == cfg["primary_metric"], "yes", "-")
    table["Significant"] = np.where(table["p (Holm)"] < cfg["alpha"], "yes", "-")
    return table.round(4)
