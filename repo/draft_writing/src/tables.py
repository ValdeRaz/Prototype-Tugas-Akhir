import json
import re
from pathlib import Path

import pandas as pd

CONFIG = Path(__file__).resolve().parent.parent / "config" / "tables.json"
MODELS = {"RandomForest": "RF", "AdaBoost": "AB", "XGBoost": "XGB"}
ENSEMBLES = {"MajorityVoting": "Majority voting", "SoftVoting": "Soft voting", "WeightedEnsemble": "Weighted ensemble"}
BASELINES = {"NoSelection": "No selection", "RandomMask": "Random mask"}
ROW_END = r" \\"


def load_config():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    cfg["root"] = (CONFIG.parent.parent / cfg["root"]).resolve()
    return cfg


def metrics(cfg, run, name="full_metrics"):
    return pd.read_csv(cfg["root"] / "results/metrics" / run / f"{name}.csv")


def fmt(cfg, value):
    return f"{value:.{cfg['decimals']}f}"


def method_name(method):
    if method in MODELS:
        return MODELS[method]
    if method in ENSEMBLES:
        return ENSEMBLES[method]
    if method in ("L1LogReg", "StageOnly"):
        return {"L1LogReg": "L1 logistic regression", "StageOnly": "Stage-only logistic regression"}[method]
    reference, model = method.split("/")
    return f"{BASELINES[reference]} {MODELS[model]}"


def write(cfg, name, lines):
    folder = cfg["root"] / cfg["output_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tabular(spec, header, lines):
    return [rf"\begin{{tabular}}{{{spec}}}", r"\hline", header + ROW_END, r"\hline", *lines, r"\hline", r"\end{tabular}"]


def main_row(cfg, name, row, columns):
    low, high = re.findall(r"[-\d.]+", row["Balanced Accuracy 95% CI"])[:2]
    cells = [f"{fmt(cfg, row[columns[0]])} ({float(low):.3f}--{float(high):.3f})"] + [fmt(cfg, row[c]) for c in columns[1:]]
    return f"{name} & " + " & ".join(cells) + ROW_END


def main_table(cfg):
    table = metrics(cfg, cfg["main_run"])
    columns = ["Balanced Accuracy", "Recall", "F1", "PR-AUC"]
    lines = []
    for scheme in sorted(s for s in table["Scheme"].unique() if s != "-"):
        if lines:
            lines.append(r"\hline")
        lines += [rf"\multicolumn{{5}}{{|c|}}{{\textbf{{{scheme}}}}}" + ROW_END, r"\hline"]
        part = table[table["Scheme"] == scheme]
        for method in [*MODELS, *ENSEMBLES]:
            row = part[part["Method"] == method].iloc[0]
            lines.append(main_row(cfg, method_name(method), row, columns))
    lines += [r"\hline", r"\multicolumn{5}{|c|}{\textbf{Baselines}}" + ROW_END, r"\hline"]
    for _, row in table[table["Scheme"] == "-"].iterrows():
        lines.append(main_row(cfg, method_name(row["Method"]), row, columns))
    header = r"\textbf{Method} & \textbf{BA (95\% interval)} & \textbf{Recall} & \textbf{$F_1$} & \textbf{PR-AUC}"
    write(cfg, "table_main", tabular("|l|c|c|c|c|", header, lines))


def protocol_table(cfg):
    """Protocol comparison of the submitted paper (P1 to P4) with the filter and random-subset references; BA and F1 per classifier."""
    planned = pd.read_csv(cfg["root"] / "results/analyses" / cfg["main_run"] / "planned_metrics.csv")
    main, filters = metrics(cfg, cfg["main_run"]), metrics(cfg, cfg["filters_run"])
    sources = [(label, planned, f"{name}/{{model}}") for label, name in (
        ("P1: Base$\\to$Default", "P1: Baseline -> Default"), ("P2: Base$\\to$Tuning", "P2: Baseline -> Tuning"),
        ("P3: SA$\\to$Default", "P3: SA -> Default"), ("P4: SA$\\to$Tuning", "P4: SA -> Tuning"))]
    sources += [("ANOVA F$\\to$Tuning", filters, "AnovaTopK/{model}"), ("MI$\\to$Tuning", filters, "MutualInfoTopK/{model}"),
                ("Random$\\to$Tuning", main, "RandomMask/{model}")]
    lines = []
    for label, table, pattern in sources:
        cells = []
        for model in MODELS:
            row = table[table["Method"] == pattern.format(model=model)].iloc[0]
            cells += [fmt(cfg, row["Balanced Accuracy"]), fmt(cfg, row["F1"])]
        lines.append(f"{label} & " + " & ".join(cells) + ROW_END)
    lines.insert(4, r"\hline")
    header = (r"\textbf{Protocol} & \multicolumn{2}{c|}{\textbf{RF}} & \multicolumn{2}{c|}{\textbf{AdaBoost}} & "
              r"\multicolumn{2}{c|}{\textbf{XGBoost}} \\" + "\n" + r"\cline{2-7}" + "\n" + r" & BA & $F_1$ & BA & $F_1$ & BA & $F_1$")
    write(cfg, "table_protocol", tabular("|l|c|c|c|c|c|c|", header, lines))


def scheme_blocks(cfg, columns, rows_for, spec, header):
    """Tables with one centered scheme row followed by the model rows of that scheme."""
    lines = []
    for scheme in ("SA-1", "SA-2", "SA-3"):
        lines += [rf"\multicolumn{{{len(columns) + 1}}}{{|c|}}{{\textbf{{{scheme}}}}}" + ROW_END, r"\hline"]
        lines += [f"{name} & " + " & ".join(values) + ROW_END for name, values in rows_for(scheme)]
        lines.append(r"\hline")
    return tabular(spec, header, lines[:-1])


def selection_table(cfg):
    """Selection summary and inner against outer estimates of the nine SA classifier combinations."""
    root = cfg["root"]
    data = pd.read_csv(root / "results/metrics" / cfg["main_run"] / "selection_diagnostics.csv")
    mean = data.groupby(["Scheme", "Model"])[["Selected Features", "Final Fitness"]].mean()
    gap = pd.read_csv(root / "results/analyses" / cfg["main_run"] / "objective_gap.csv").set_index(["Scheme", "Model"])
    names = {"RandomForest": "Random Forest", "AdaBoost": "AdaBoost", "XGBoost": "XGBoost"}

    def rows(scheme):
        out = []
        for model, name in names.items():
            g = gap.loc[(scheme, model)]
            out.append((name, [f"{mean.loc[(scheme, model), 'Selected Features']:.1f}", f"{1 - mean.loc[(scheme, model), 'Final Fitness']:.4f}",
                               fmt(cfg, g["Inner CV F1"]), fmt(cfg, g["Outer F1"]), fmt(cfg, g["Inner SA Balanced Accuracy"]),
                               fmt(cfg, g["Outer Balanced Accuracy"])]))
        return out
    header = (r"\textbf{Model} & \textbf{Features} & \textbf{SA Score} & \textbf{Inner $F_1$} & \textbf{Outer $F_1$} & "
              r"\textbf{Inner BA} & \textbf{Outer BA}")
    write(cfg, "table_selection", scheme_blocks(cfg, range(6), rows, "|l|c|c|c|c|c|c|", header))


def specimens(cfg):
    frame = pd.read_csv(cfg["root"] / "datasets/gse21510/lcm_cancer.csv.gz", usecols=[0, 1, 2, 3], index_col=0)
    lines = []
    for label, value in (("Recurrence", 1), ("No recurrence", 0)):
        chosen = frame["recurrence"] == value
        lines.append(f"{label} ({int(chosen.sum())}): " + ", ".join(sorted(frame.index[chosen])) + ".")
        lines.append("")
    write(cfg, "specimens", lines)


def main():
    cfg = load_config()
    specimens(cfg)
    main_table(cfg)
    protocol_table(cfg)
    selection_table(cfg)
    print(cfg["root"] / cfg["output_dir"])


if __name__ == "__main__":
    main()
