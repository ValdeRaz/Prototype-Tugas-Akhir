# Code for "Simulated Annealing-Optimized Ensemble Weighting for Predicting Postoperative Metastatic Recurrence in Colorectal Cancer from Microarray Gene Expression Data"

This archive holds only the code needed to reproduce the revised paper. Data, trained models and result files are not included.

## Layout

| Folder | Role |
|---|---|
| `repo/crc-sa_ensemble-classification/` | dataset build, patient-grouped nested cross-validation (SA selection, tuning, ensembles, baselines), metrics, significance tests, analyses, legitimacy checks |
| `repo/draft_writing/` | tables and figures of the paper from the result files, LaTeX build |

Paths are relative to the project root, which holds `repo/`, `datasets/`, `models/`, `results/`, `logs/` and `draft/` (`config/paths.json`, `config/*.json`). Each repository has its own environment: run `uv sync` inside it once.

## Data

Download the GEO series matrix of GSE21510 from NCBI GEO (https://ftp.ncbi.nlm.nih.gov/geo/series/GSE21nnn/GSE21510/matrix/GSE21510_series_matrix.txt.gz) to `datasets/gse21510/`. All other inputs are built from it.

## Commands (from `repo/crc-sa_ensemble-classification/`)

| Step | Command | Produces |
|---|---|---|
| 1. Dataset (84 cancer LCM specimens, one per patient; Appendix) | `uv run python -m src.build_dataset` | `datasets/gse21510/sample_table.csv`, `lcm_cancer.csv.gz` |
| 2. Main run (3 repeats of 5 patient-grouped outer folds, SA-1 to SA-3, three classifiers, ensembles, baselines) | `uv run python -m src.run --experiment config/experiments/grouped_nested.json` | run id `grouped_nested_<date>`; predictions, metrics, models; resume with `--run <id>` |
| 3. Filter references (ANOVA F, mutual information; Table IV) | `uv run python -m src.run --experiment config/experiments/grouped_nested_filters.json` | run id `grouped_nested_filters_<date>` |
| 4. Metrics with 95% patient-level bootstrap intervals (Table III) | `uv run python -m src.report --run <main id>` | `results/metrics/<main id>/full_metrics.csv` |
| 5. Paired bootstrap tests with Holm correction | `uv run python -m src.significance --run <main id>` | `significance.csv` |
| 6. Fitted classifiers for inference | `uv run python -m src.rebuild --run <main id>` | `models/<main id>/fitted/` |
| 7. Analyses: confusion counts, Friedman, Wilcoxon, McNemar, ensemble variants and weights (Figs. 2, 3), inner against outer estimates and tuned parameters (Table II), protocol comparison P1 to P4 and tree-level weighting (Table IV, Fig. 3) | `uv run python -m src.analyze --run <main id>` | `results/analyses/<main id>/*.csv` |
| 8. Comparisons with the filter run | `uv run python -m src.arms --main <main id> --filters <filters id> --out <main id>` | `arms_metrics.csv`, `arms_tests.csv` |
| 9. Legitimacy checks without retraining | `uv run python -m src.verify --run <main id> --filters <filters id>` | `verification.csv` (26 checks) |
| Metric self-check | `uv run python -m tests.test_metrics` | "35 metrics match scikit-learn" |

## Commands (from `repo/draft_writing/`)

| Step | Command | Produces |
|---|---|---|
| Tables II to IV and the appendix list | `uv run python -m src.tables` | `draft/components/table_*.tex`, `specimens.tex` (run ids in `config/tables.json`) |
| Figs. 1 to 3 | `uv run python -m src.figures` | `draft/components/*.pdf` (run id in `config/figures.json`) |
| Paper | `uv run python -m src.build` | `draft/build/main.pdf` (needs MiKTeX or TeX Live and `draft/text/main.tex`) |

The main run takes about 10 hours on 8 worker processes; the other steps take minutes. Seeds are fixed (base seed 42).
