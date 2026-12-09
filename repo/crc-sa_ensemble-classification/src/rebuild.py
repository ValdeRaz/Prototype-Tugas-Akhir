"""Refit the classifiers of a finished grouped nested run from its stored probes, parameters and seeds.

Every refit is checked against the stored predictions. Files go to models/<run id>/fitted/.
"""
import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from .analysis.load import load_run, save
from .config import load_paths
from .pipeline.nested import SINGLE_THREAD
from .pipeline.nested_task import _pipeline, run_task


def stored_scores(data, name, scheme, method, eval_ids):
    frame = data.predictions
    part = frame[(frame["context"] == name) & (frame["scheme"] == scheme) & (frame["method"] == method)]
    return part.set_index("sample").loc[eval_ids, "y_score"].to_numpy()


def rebuild_models(data, folder):
    for name, context in tqdm(data.contexts.items(), desc="scheme models"):
        for scheme_index, scheme in enumerate(data.schemes):
            seed = data.cfg["seed"] + 1000 * context["rep"] + 100 * context["fold"] + 10 * scheme_index
            for index, model in enumerate(data.models):
                unit = data.results[f"{name}/{scheme}"]["units"][model]
                file = folder / f"{name}__{scheme}__{model}.joblib"
                if file.exists():
                    continue
                X, X_eval = context["X_train"][unit["features"]], context["X_eval"][unit["features"]]
                fitted = _pipeline(data.cfg, model, seed + index).set_params(**unit["best_params"]).fit(X, context["y_train"])
                gap = np.abs(fitted.predict_proba(X_eval)[:, 1] - stored_scores(data, name, scheme, model, list(X_eval.index))).max()
                joblib.dump({"fitted": fitted, "features": unit["features"], "params": unit["best_params"],
                             "max_score_gap": float(gap)}, file)


def rebuild_baselines(data, folder):
    kinds = [*data.schemes, "baselines"]
    payloads = []
    for name, context in data.contexts.items():
        file = folder / f"{name}__baselines.joblib"
        if file.exists():
            continue
        seed = data.cfg["seed"] + 1000 * context["rep"] + 100 * context["fold"] + 10 * kinds.index("baselines")
        payloads.append({**context, "cfg": data.cfg, "context": name, "kind": "baselines", "seed": seed, "file": file})
    for variable in SINGLE_THREAD:
        os.environ[variable] = "1"
    with ProcessPoolExecutor(max_workers=data.cfg["nested"]["workers"]) as pool:
        for _ in tqdm(pool.map(run_task, payloads), total=len(payloads), desc="baseline models"):
            pass


def check(data, folder):
    rows = []
    for file in sorted(folder.glob("*.joblib")):
        content = joblib.load(file)
        if "max_score_gap" in content:
            rows.append({"File": file.name, "Max Score Gap": content["max_score_gap"]})
            continue
        name = file.name.split("__")[0]
        gaps = [np.abs(np.asarray(score, dtype=float) - stored_scores(data, name, scheme, method, content["eval_index"])).max()
                for (scheme, method), (_, score) in content["predictions"].items()]
        rows.append({"File": file.name, "Max Score Gap": max(gaps)})
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="refit and save the classifiers of a finished grouped nested run")
    parser.add_argument("--paths", default="config/paths.json")
    parser.add_argument("--run", required=True)
    args = parser.parse_args()

    data = load_run(load_paths(args.paths), args.run)
    folder = data.run.models / "fitted"
    folder.mkdir(exist_ok=True)
    rebuild_models(data, folder)
    rebuild_baselines(data, folder)
    table = check(data, folder)
    save(data, "rebuild_check", table)
    data.run.log.info("rebuilt %d files, largest score gap %.2e", len(table), table["Max Score Gap"].max())
    print(f"{len(table)} files, largest score gap {table['Max Score Gap'].max():.2e}")


if __name__ == "__main__":
    main()
