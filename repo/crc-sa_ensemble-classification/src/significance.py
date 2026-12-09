import argparse
import warnings

import pandas as pd

from .config import load_experiment, load_paths
from .pipeline.significance_report import significance_table
from .utils import open_run


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="paired bootstrap significance tests for a finished grouped nested run")
    parser.add_argument("--paths", default="config/paths.json")
    parser.add_argument("--config", default="config/significance.json")
    parser.add_argument("--run", required=True)
    args = parser.parse_args()

    paths, cfg = load_paths(args.paths), load_experiment(args.config)
    run = open_run(paths, args.run)
    predictions = pd.read_csv(run.inferences / "predictions.csv", encoding="utf-8")
    table = significance_table(predictions, cfg)
    table.to_csv(run.metrics / "significance.csv", index=False, encoding="utf-8")
    run.log.info("significance tests written: %d rows, %d significant after Holm", len(table), (table["Significant"] == "yes").sum())
    print(run.metrics / "significance.csv")


if __name__ == "__main__":
    main()
