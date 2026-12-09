import json
from dataclasses import dataclass

import pandas as pd

from ..pipeline.nested import build_contexts
from ..pipeline.nested_report import load_results
from ..utils import open_run

KEY = ["scheme", "method"]


@dataclass
class RunData:
    paths: object
    run: object
    cfg: dict
    predictions: pd.DataFrame
    contexts: dict
    results: dict
    stage: pd.Series

    @property
    def schemes(self):
        return list(self.cfg["selection"]["schemes"])

    @property
    def models(self):
        return list(self.cfg["tuning"]["models"])


def load_run(paths, run_id):
    run = open_run(paths, run_id)
    cfg = json.loads((run.analyses / "summary.json").read_text(encoding="utf-8"))["experiment"]
    predictions = pd.read_csv(run.inferences / "predictions.csv", encoding="utf-8")
    contexts = build_contexts(paths, cfg)
    kinds = cfg["nested"].get("kinds", [*cfg["selection"]["schemes"], "baselines"])
    results = load_results(run, contexts, kinds)
    frame = pd.read_csv(paths.datasets / cfg["data"]["file"], index_col=0, usecols=[0, *range(1, 4)])
    return RunData(paths, run, cfg, predictions, contexts, results, frame[cfg["data"]["stage"]].astype(str))



def save(data, name, table):
    table.to_csv(data.run.analyses / f"{name}.csv", index=False, encoding="utf-8", na_rep="-")
