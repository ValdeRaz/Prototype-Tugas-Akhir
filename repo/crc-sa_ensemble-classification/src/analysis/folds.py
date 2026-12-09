import itertools

import numpy as np
import pandas as pd
from scipy import stats

from ..metrics import holm
from ..metrics.full import all_metrics
from ..pipeline.significance_report import build_pairs, label, load_arrays
from .load import KEY, save

TABLE_KEY = ["Scheme", "Method"]


def fold_table(data, names):
    rows = []
    for (scheme, method, context), part in data.predictions.groupby(KEY + ["context"], sort=False):
        metrics = all_metrics(part["y_true"], part["y_pred"], part["y_score"])
        rows.append({"Scheme": scheme, "Method": method, "Context": context, "Repeat": part["rep"].iloc[0],
                     "Fold": part["fold"].iloc[0], "N": len(part), "Positives": int(part["y_true"].sum()),
                     **{n: metrics[n] for n in names}})
    return pd.DataFrame(rows)


def fold_summary(table, names):
    summary = table.groupby(TABLE_KEY, sort=False)[names].agg(["mean", "std", "min", "max"])
    summary.columns = [f"{a} {b}" for a, b in summary.columns]
    return summary.reset_index()


def wilcoxon_table(table, pairs, alpha):
    wide = table.pivot_table(index="Context", columns=TABLE_KEY, values="Balanced Accuracy", sort=False)
    rows = []
    for family, a, b in pairs:
        diff = (wide[a] - wide[b]).to_numpy()
        p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        rows.append({"Family": family, "A": label(a), "B": label(b), "Folds": len(diff),
                     "Mean Difference": diff.mean(), "A Better": int((diff > 0).sum()),
                     "Tied": int((diff == 0).sum()), "B Better": int((diff < 0).sum()), "p": p})
    out = pd.DataFrame(rows)
    out["p (Holm)"] = np.nan
    for _, group in out.groupby("Family"):
        out.loc[group.index, "p (Holm)"] = holm(group["p"].to_numpy())
    out["Significant"] = np.where(out["p (Holm)"] < alpha, "yes", "-")
    return out.round(4)


def friedman(table, alpha):
    wide = table.pivot_table(index="Context", columns=TABLE_KEY, values="Balanced Accuracy", sort=False)
    n, k = wide.shape
    ranks = wide.apply(lambda row: stats.rankdata(-row.to_numpy()), axis=1, result_type="expand")
    ranks.columns = wide.columns
    statistic, p = stats.friedmanchisquare(*(wide[c].to_numpy() for c in wide.columns))
    critical = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    mean_rank = ranks.mean()
    summary = pd.DataFrame([{"Methods": k, "Folds": n, "Friedman Statistic": statistic, "p": p,
                             "Nemenyi Critical Difference": critical}])
    order = mean_rank.sort_values()
    rank_table = pd.DataFrame({"Scheme": [c[0] for c in order.index], "Method": [c[1] for c in order.index],
                               "Mean Rank": order.to_numpy()})
    pairs = pd.DataFrame([{"A": label(a), "B": label(b), "Rank Difference": mean_rank[a] - mean_rank[b],
                           "Beyond Critical Difference": "yes" if abs(mean_rank[a] - mean_rank[b]) > critical else "-"}
                          for a, b in itertools.combinations(order.index, 2)])
    return summary.round(4), rank_table.round(4), pairs.round(4)


def mcnemar_table(data, pairs, alpha):
    arrays, truth = load_arrays(data.predictions)
    rows = []
    for family, a, b in pairs:
        right_a, right_b = arrays[a][0] == truth, arrays[b][0] == truth
        only_a, only_b = (right_a & ~right_b).sum(axis=1), (~right_a & right_b).sum(axis=1)
        p = [1.0 if x + y == 0 else stats.binomtest(int(min(x, y)), int(x + y), 0.5).pvalue for x, y in zip(only_a, only_b)]
        rows.append({"Family": family, "A": label(a), "B": label(b), "Only A Correct": only_a.mean(),
                     "Only B Correct": only_b.mean(), **{f"p Repeat {i}": v for i, v in enumerate(p)}, "p": max(p)})
    out = pd.DataFrame(rows)
    out["p (Holm)"] = np.nan
    for _, group in out.groupby("Family"):
        out.loc[group.index, "p (Holm)"] = holm(group["p"].to_numpy())
    out["Significant"] = np.where(out["p (Holm)"] < alpha, "yes", "-")
    return out.round(4)


def permutation_test(data, n_perm, seed):
    arrays, truth = load_arrays(data.predictions)
    keys = list(arrays)
    pred = np.stack([arrays[k][0] for k in keys]).astype(float)
    n = truth.size
    rng = np.random.default_rng(seed)

    def balanced(y):
        pos = y.sum()
        tp = pred @ y
        fp = pred.sum(axis=2) - tp
        return ((tp / pos + (n - pos - fp) / (n - pos)) / 2).mean(axis=1)

    observed = balanced(truth.astype(float))
    null = np.stack([balanced(rng.permutation(truth).astype(float)) for _ in range(n_perm)])
    return pd.DataFrame({
        "Scheme": [k[0] for k in keys], "Method": [k[1] for k in keys], "Balanced Accuracy": observed,
        "p": ((null >= observed).sum(axis=0) + 1) / (n_perm + 1),
        "p (maximum over methods)": [((null.max(axis=1) >= o).sum() + 1) / (n_perm + 1) for o in observed],
    }).round(4)


def run(data, cfg, significance):
    names = cfg["fold_metrics"]
    table = fold_table(data, names)
    save(data, "fold_metrics", table.round(4))
    save(data, "fold_summary", fold_summary(table, names).round(4))
    keys = list(dict.fromkeys(zip(data.predictions["scheme"], data.predictions["method"])))
    pairs = build_pairs(keys, significance)
    save(data, "wilcoxon_folds", wilcoxon_table(table, pairs, significance["alpha"]))
    summary, ranks, nemenyi = friedman(table, cfg["nemenyi_alpha"])
    save(data, "friedman_summary", summary)
    save(data, "friedman_ranks", ranks)
    save(data, "nemenyi_pairs", nemenyi)
    save(data, "mcnemar", mcnemar_table(data, pairs, significance["alpha"]))
    save(data, "permutation_test", permutation_test(data, cfg["permutations"], cfg["seed"]))
