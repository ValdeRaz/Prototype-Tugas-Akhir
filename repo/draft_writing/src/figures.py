import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIG = Path(__file__).resolve().parent.parent / "config" / "figures.json"
VARIANTS = [("SoftVoting", "uniform, 0.5"), ("UniformWeightsTunedThreshold", "uniform, tuned"),
            ("WeightedEnsemble", "SA weights, tuned")]
TREE_VARIANTS = [("Tree uniform, 0.5", "uniform, 0.5"), ("Tree uniform, tuned threshold", "uniform, tuned"),
                 ("Tree SA-weighted", "SA weights, tuned")]


def load_config():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    cfg["root"] = (CONFIG.parent.parent / cfg["root"]).resolve()
    return cfg


def interval(text):
    return [float(v) for v in re.findall(r"[-\d.]+", text)]


def save(fig, cfg, name):
    folder = cfg["root"] / cfg["output_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def convergence(cfg):
    curves = json.loads((cfg["root"] / "results/analyses" / cfg["run"] / "convergence.json").read_text(encoding="utf-8"))
    schemes = sorted({s for ctx in curves.values() for s in ctx})
    models = sorted({m for ctx in curves.values() for s in ctx.values() for m in s})
    fig, axes = plt.subplots(len(schemes), 1, figsize=(cfg["column_width_in"], 2.5), sharex=True, sharey=True)
    styles = dict(zip(models, ["-", "--", ":"]))
    for axis, scheme in zip(axes, schemes):
        for model in models:
            runs = [1 - np.minimum.accumulate(ctx[scheme][model][1]) for ctx in curves.values()]  # SA score 1 - f(S), rises as the search improves
            axis.plot(np.arange(len(runs[0])), np.mean(runs, axis=0), styles[model], color=cfg["highlight"], lw=1.1, label=model)
        axis.set_ylabel(f"{scheme}\nSA score")
    axes[-1].set_xlabel("Iteration")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    save(fig, cfg, "convergence")


def ensemble_factors(cfg):
    """Tree-level and cross-classifier ensembles: uniform weights at 0.5, uniform weights with a tuned threshold, SA weights."""
    folder = cfg["root"] / "results/analyses" / cfg["run"]
    tree, cross = pd.read_csv(folder / "planned_metrics.csv"), pd.read_csv(folder / "ensemble_variants_metrics.csv")
    schemes = ["SA-1", "SA-2", "SA-3"]
    bars = [(tree, method, f"Tree: {name}", True) for method, name in TREE_VARIANTS]
    bars += [(cross, method, f"Classifier: {name}", False) for method, name in VARIANTS]
    shades = ["#bdbdbd", cfg["neutral"], cfg["highlight"]] * 2
    width = 0.13
    fig, axis = plt.subplots(figsize=(cfg["column_width_in"], 1.9))
    for i, (table, method, name, hatched) in enumerate(bars):
        rows = table[table["Method"] == method].set_index("Scheme").loc[schemes]
        value = rows["Balanced Accuracy"].to_numpy()
        low, high = zip(*rows["Balanced Accuracy 95% CI"].map(interval))
        axis.bar(np.arange(len(schemes)) + (i - 2.5) * width, value, width, color=shades[i], label=name,
                 hatch="////" if hatched else None, edgecolor="white", linewidth=0,
                 yerr=[value - low, np.array(high) - value], error_kw={"lw": 0.6})
    axis.axhline(0.5, color="black", lw=0.6, ls=":")
    axis.set_xticks(np.arange(len(schemes)), schemes)
    axis.set_ylabel("Balanced accuracy")
    axis.set_ylim(0.3, 0.8)
    axis.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, cfg, "ensemble_factors")


def ensemble_weights(cfg):
    table = pd.read_csv(cfg["root"] / "results/analyses" / cfg["run"] / "ensemble_weights_summary.csv")
    schemes, models = sorted(table["Scheme"].unique()), ["RandomForest", "AdaBoost", "XGBoost"]
    width = 0.26
    fig, axis = plt.subplots(figsize=(cfg["column_width_in"], 1.6))
    shades = ["#bdbdbd", "#8c8c8c", cfg["highlight"]]
    for i, model in enumerate(models):
        rows = table[table["Model"] == model].set_index("Scheme").loc[schemes]
        axis.bar(np.arange(len(schemes)) + (i - 1) * width, rows["Mean"], width, color=shades[i], label=model,
                 yerr=rows["Std"], error_kw={"lw": 0.6})
    axis.axhline(0.45, color="black", lw=0.6, ls="--")
    axis.text(len(schemes) - 0.5, 0.455, "cap 0.45", ha="right", va="bottom")
    axis.set_xticks(np.arange(len(schemes)), schemes)
    axis.set_ylabel("Weight (mean, SD)")
    axis.set_ylim(0, 0.6)
    axis.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, cfg, "ensemble_weights")


def main():
    cfg = load_config()
    plt.rcParams.update({"font.size": cfg["font_size"], "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "font.family": "serif"})
    convergence(cfg)
    ensemble_weights(cfg)
    ensemble_factors(cfg)
    print(cfg["root"] / cfg["output_dir"])


if __name__ == "__main__":
    main()
