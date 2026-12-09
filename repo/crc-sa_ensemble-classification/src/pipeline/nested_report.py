import itertools
import json

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..metrics import point_metrics, repeated_metrics


def load_results(run, contexts, kinds):
    # artifacts written by this pipeline's own workers
    return {
        f"{name}/{kind}": joblib.load(run.models / f"{name}__{kind}.joblib")
        for name in contexts
        for kind in kinds
    }


def prediction_table(results):
    frames = []
    for res in results.values():
        for (scheme, method), (label, score) in res["predictions"].items():
            frames.append(pd.DataFrame({
                "context": res["context"], "rep": res["rep"], "fold": res["fold"], "scheme": scheme,
                "method": method, "sample": res["eval_index"], "y_true": res["y_eval"],
                "y_score": score, "y_pred": label,
            }))
    return pd.concat(frames, ignore_index=True)


def metric_tables(predictions, n_boot, seed):
    keys = ["scheme", "method"]
    per_repeat = []
    for key, part in predictions.groupby(keys + ["rep"], sort=False):
        per_repeat.append({
            "scheme": key[0], "method": key[1], "rep": key[2],
            **point_metrics(part["y_true"], part["y_pred"], part["y_score"]),
        })
    per_repeat = pd.DataFrame(per_repeat)
    summary = per_repeat.drop(columns="rep").groupby(keys, sort=False).agg(["mean", "std"]).round(4)
    summary.columns = [f"{a} {b}" for a, b in summary.columns]

    full = []
    for key, part in tqdm(predictions.groupby(keys, sort=False), desc="bootstrap"):
        full.append({"Scheme": key[0], "Method": key[1], **repeated_metrics(part, n_boot, seed)})
    return per_repeat.round(4), summary.reset_index(), pd.DataFrame(full)


def diagnostics(results, cfg):
    sel = cfg["selection"]
    rows, weights, sets = [], [], {}
    for res in results.values():
        if res["scheme"] == "-":
            continue
        for model, unit in res["units"].items():
            values = np.asarray(unit["convergence"][1])
            sets.setdefault((res["scheme"], model), []).append(set(unit["features"]))
            rows.append({
                "Context": res["context"], "Scheme": res["scheme"], "Model": model,
                "Selected Features": len(unit["features"]),
                "AFFX Selected": sum(f.startswith("AFFX") for f in unit["features"]),
                "First Fitness": round(float(values[0]), 4), "Final Fitness": round(unit["fitness"], 4),
                "Improving Iterations": int((np.diff(np.minimum.accumulate(values)) < 0).sum()),
                "Cooling": round(unit["cooling"], 4),
                "Final Temperature": round(sel["initial_temperature"] * unit["cooling"] ** sel["max_iters"], 5),
                "Inner CV F1 Mean": round(unit["inner_cv"][0], 4), "Inner CV F1 Std": round(unit["inner_cv"][1], 4),
            })
        weights.append({
            "Context": res["context"], "Scheme": res["scheme"],
            **dict(zip(res["models"], np.round(res["weights"], 4))),
            "Threshold": res["threshold"], "Inner F1": round(res["ensemble_inner_f1"], 4),
        })
    stability = [{
        "Scheme": scheme, "Model": model, "Runs": len(selected),
        "Mean Selected": round(float(np.mean([len(s) for s in selected])), 1),
        "Mean Pairwise Jaccard": round(float(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(selected, 2)])), 4),
    } for (scheme, model), selected in sets.items()]
    return pd.DataFrame(rows), pd.DataFrame(weights), pd.DataFrame(stability)


def rewrite_metrics(run, cfg):
    predictions = pd.read_csv(run.inferences / "predictions.csv", encoding="utf-8")
    tables = dict(zip(("cv_by_repeat", "cv_summary", "full_metrics"),
                      metric_tables(predictions, cfg["report"]["n_boot"], cfg["seed"])))
    for name, table in tables.items():
        table.to_csv(run.metrics / f"{name}.csv", index=False, encoding="utf-8", na_rep="-")


def write_outputs(results, cfg, run):
    predictions = prediction_table(results)
    predictions.to_csv(run.inferences / "predictions.csv", index=False, encoding="utf-8")
    per_repeat, summary, full = metric_tables(predictions, cfg["report"]["n_boot"], cfg["seed"])
    selection, weights, stability = diagnostics(results, cfg)
    tables = {
        "cv_by_repeat": per_repeat, "cv_summary": summary, "full_metrics": full,
        "selection_diagnostics": selection, "ensemble_weights": weights, "feature_stability": stability,
    }
    for name, table in tables.items():
        table.to_csv(run.metrics / f"{name}.csv", index=False, encoding="utf-8", na_rep="-")

    def nested(field):
        out = {}
        for res in results.values():
            for model, unit in res["units"].items():
                out.setdefault(res["context"], {}).setdefault(res["scheme"], {})[model] = unit[field]
        return out

    best_params = nested("best_params")
    for res in results.values():
        for name, fit in res.get("fits", {}).items():
            best_params.setdefault(res["context"], {}).setdefault("-", {})[name] = fit["params"]

    files = {
        "convergence.json": nested("convergence"),
        "selected_features.json": nested("features"),
        "best_params.json": best_params,
        "summary.json": {"experiment": cfg},
    }
    for file, content in files.items():
        ((run.parameters if file == "best_params.json" else run.analyses) / file).write_text(json.dumps(content, indent=2, default=str), encoding="utf-8")
