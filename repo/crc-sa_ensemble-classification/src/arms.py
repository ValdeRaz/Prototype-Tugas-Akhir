"""Compare ablation runs with the main grouped nested run on the same patients."""
import argparse
import warnings

import numpy as np
import pandas as pd

from .analysis.compare import paired_table
from .config import load_experiment, load_paths
from .pipeline.nested_report import metric_tables
from .utils import open_run

ENSEMBLES = ["MajorityVoting", "SoftVoting", "WeightedEnsemble"]


def read_predictions(paths, run_id, tag=None):
    frame = pd.read_csv(open_run(paths, run_id).inferences / "predictions.csv", encoding="utf-8")
    if tag:
        frame["scheme"] = np.where(frame["scheme"] == "-", "-", frame["scheme"] + f" [{tag}]")
    return frame


def selection_scores(paths, run_id, tag):
    run = open_run(paths, run_id)
    table = pd.read_csv(run.metrics / "selection_diagnostics.csv", encoding="utf-8")
    summary = table.groupby(["Scheme", "Model"], sort=False)[["Inner CV F1 Mean", "Final Fitness", "Selected Features"]].mean()
    return summary.reset_index().assign(Arm=tag)


def arm_pairs(main, arms, schemes, models):
    pairs = []
    for tag in arms:
        for scheme in schemes:
            for method in [*models, *ENSEMBLES]:
                pairs.append((f"{tag}_vs_main", (f"{scheme} [{tag}]", method), (scheme, method)))
    return pairs


def filter_pairs(frame, schemes, models):
    filters = sorted(m for s, m in zip(frame["scheme"], frame["method"]) if s == "-" and m.startswith(("Anova", "MutualInfo")))
    filters = list(dict.fromkeys(filters))
    pairs = []
    for name in filters:
        model = name.split("/")[1]
        pairs += [("filter_vs_selection", ("-", name), (scheme, model)) for scheme in schemes]
        pairs += [("filter_vs_baseline", ("-", name), ("-", f"{ref}/{model}")) for ref in ("NoSelection", "RandomMask")]
    return pairs


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="metrics and paired tests of ablation runs against the main run")
    parser.add_argument("--paths", default="config/paths.json")
    parser.add_argument("--significance", default="config/significance.json")
    parser.add_argument("--analysis", default="config/analysis.json")
    parser.add_argument("--main", required=True)
    parser.add_argument("--arm", action="append", default=[], help="label=run id of a same-patient SA arm")
    parser.add_argument("--filters", default=None, help="run id of the standard feature selection run")
    parser.add_argument("--out", required=True, help="run id whose folders receive the outputs")
    args = parser.parse_args()

    paths = load_paths(args.paths)
    significance, analysis = load_experiment(args.significance), load_experiment(args.analysis)
    main_run = open_run(paths, args.main)
    cfg = load_experiment(main_run.analyses / "summary.json")["experiment"]
    schemes, models = list(cfg["selection"]["schemes"]), list(cfg["tuning"]["models"])

    frames, selection = [read_predictions(paths, args.main)], [selection_scores(paths, args.main, "main")]
    arms = dict(item.split("=", 1) for item in args.arm)
    for tag, run_id in arms.items():
        frames.append(read_predictions(paths, run_id, tag))
        selection.append(selection_scores(paths, run_id, tag))
    pairs = arm_pairs(args.main, arms, schemes, models)
    if args.filters:
        frames.append(read_predictions(paths, args.filters))
        pairs += filter_pairs(frames[-1], schemes, models)
    combined = pd.concat(frames, ignore_index=True).drop_duplicates(["scheme", "method", "rep", "sample"])

    out = open_run(paths, args.out)
    _, _, metrics = metric_tables(combined, cfg["report"]["n_boot"], cfg["seed"])
    metrics.to_csv(out.analyses / "arms_metrics.csv", index=False, encoding="utf-8", na_rep="-")
    pd.concat(selection).to_csv(out.analyses / "arms_selection.csv", index=False, encoding="utf-8")
    table = paired_table(combined, pairs, analysis["comparison_metrics"], significance["n_boot"], significance["seed"], significance["alpha"])
    table.to_csv(out.analyses / "arms_tests.csv", index=False, encoding="utf-8", na_rep="-")
    print(out.analyses)


if __name__ == "__main__":
    main()
