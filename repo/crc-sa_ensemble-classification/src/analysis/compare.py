import numpy as np
import pandas as pd

from ..metrics import NAMES, difference, holm, paired_bootstrap
from ..pipeline.significance_report import label, load_arrays


def paired_table(predictions, pairs, metrics, n_boot, seed, alpha):
    """pairs are (family, key_a, key_b) with keys (scheme, method); one paired bootstrap over all methods present."""
    arrays, truth = load_arrays(predictions)
    keys, point, boots = paired_bootstrap(arrays, truth, n_boot, seed)
    index = {key: i for i, key in enumerate(keys)}
    rows = []
    for family, a, b in pairs:
        for name in metrics:
            est, low, high, p = difference(point, boots, index[a], index[b], NAMES.index(name))
            rows.append({"Family": family, "A": label(a), "B": label(b), "Metric": name,
                         "Difference (A - B)": est, "CI Low": low, "CI High": high, "p": p})
    table = pd.DataFrame(rows)
    table["p (Holm)"] = np.nan
    for _, group in table.groupby(["Family", "Metric"]):
        table.loc[group.index, "p (Holm)"] = holm(group["p"].to_numpy())
    table["Significant"] = np.where(table["p (Holm)"] < alpha, "yes", "-")
    return table.round(4)
