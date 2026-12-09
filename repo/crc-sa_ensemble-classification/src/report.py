import argparse
import json
import warnings

from .config import load_paths
from .pipeline.metrics_report import write_full_metrics
from .pipeline.nested_report import rewrite_metrics
from .utils import open_run


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="metric tables with bootstrap intervals for a finished run")
    parser.add_argument("--paths", default="config/paths.json")
    parser.add_argument("--run", required=True)
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run = open_run(load_paths(args.paths), args.run)
    cfg = json.loads((run.analyses / "summary.json").read_text(encoding="utf-8"))["experiment"]
    if cfg["protocol"] == "grouped_nested":
        rewrite_metrics(run, cfg)
    else:
        write_full_metrics(run, args.boot, args.seed)
    print(run.metrics / "full_metrics.csv")


if __name__ == "__main__":
    main()
