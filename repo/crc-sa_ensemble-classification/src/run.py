import argparse
import warnings

from .config import load_experiment, load_paths
from .pipeline import run_grouped_nested
from .utils import latest_run_id, new_run_id, open_run

PROTOCOLS = {"grouped_nested": run_grouped_nested}


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", default="config/paths.json")
    parser.add_argument("--experiment", default="config/experiments/grouped_nested.json")
    parser.add_argument("--run", default=None, help="run id; pass an existing id to resume it")
    parser.add_argument("--resume", action="store_true", help="resume the latest run of this experiment")
    args = parser.parse_args()

    paths = load_paths(args.paths)
    cfg = load_experiment(args.experiment)
    run_id = args.run or (latest_run_id(paths, cfg["name"]) if args.resume else new_run_id(cfg["name"]))
    run = open_run(paths, run_id)
    PROTOCOLS[cfg["protocol"]](paths, cfg, run)
    print(f"run {run.id}: metrics in {run.metrics}, log in {paths.logs / (run.id + '.log')}")


if __name__ == "__main__":
    main()
