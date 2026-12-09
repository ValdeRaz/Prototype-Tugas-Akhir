import argparse

from .config import load_experiment, load_paths
from .data import build_dataset, read_series_matrix, sample_table


def main():
    parser = argparse.ArgumentParser(description="patient-level dataset from the GEO series matrix")
    parser.add_argument("--paths", default="config/paths.json")
    parser.add_argument("--config", default="config/datasets/gse21510_lcm.json")
    args = parser.parse_args()

    paths, cfg = load_paths(args.paths), load_experiment(args.config)
    meta, expression = read_series_matrix(paths.datasets / cfg["series_matrix"])
    table = sample_table(meta)
    table.to_csv(paths.datasets / cfg["sample_table"], encoding="utf-8")

    dataset = build_dataset(table, expression, cfg["tissue"], cfg["labels"], cfg.get("allow_repeated_patients", False))
    dataset.to_csv(paths.datasets / cfg["output"], encoding="utf-8")
    positives = int(dataset["recurrence"].sum())
    print(f"{len(dataset)} specimens, {dataset['patient'].nunique()} patients, {positives} positive, "
          f"{dataset.shape[1] - 3} probes -> {paths.datasets / cfg['output']}")


if __name__ == "__main__":
    main()
