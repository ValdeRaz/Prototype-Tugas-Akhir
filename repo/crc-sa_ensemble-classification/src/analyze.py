import argparse
import warnings

from .analysis import curves, ensemble, folds, planned, selection
from .analysis.load import load_run
from .config import load_experiment, load_paths

STEPS = {"curves": curves.run, "folds": folds.run, "ensemble": ensemble.run, "selection": selection.run,
         "planned": planned.run}
NEEDS_SIGNIFICANCE = {"folds", "ensemble", "planned"}


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description="analyses of a finished grouped nested run from its stored outputs")
    parser.add_argument("--paths", default="config/paths.json")
    parser.add_argument("--config", default="config/analysis.json")
    parser.add_argument("--run", required=True)
    parser.add_argument("--only", nargs="*", choices=STEPS, default=list(STEPS))
    args = parser.parse_args()

    cfg = load_experiment(args.config)
    significance = load_experiment(cfg["significance_config"])
    data = load_run(load_paths(args.paths), args.run)
    for name in args.only:
        step = STEPS[name]
        step(data, cfg, significance) if name in NEEDS_SIGNIFICANCE else step(data, cfg)
        data.run.log.info("analysis step %s written to %s", name, data.run.analyses)
        print(f"{name} done")


if __name__ == "__main__":
    main()
