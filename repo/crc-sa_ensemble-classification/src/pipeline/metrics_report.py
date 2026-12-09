import numpy as np
import pandas as pd
from tqdm import tqdm

from ..metrics import full_metrics


def write_full_metrics(run, n_boot, seed):
    predictions = pd.read_csv(run.inferences / "predictions.csv", encoding="utf-8")
    predictions["group"] = np.where(predictions["context"] == "test", "test", "cv_pooled")
    keys = ["group", "scheme", "method"]
    rows = []
    for key, part in tqdm(predictions.groupby(keys, sort=False), desc="metrics"):
        rows.append({
            "Group": key[0], "Scheme": key[1], "Method": key[2], "N": len(part),
            **full_metrics(part["y_true"], part["y_pred"], part["y_score"], n_boot, seed),
        })
    pd.DataFrame(rows).to_csv(run.metrics / "full_metrics.csv", index=False, encoding="utf-8")
