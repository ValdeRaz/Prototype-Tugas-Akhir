import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from ..preprocess import candidate_columns, drop_control_probes
from ..utils import Eta, set_seed
from .nested_report import load_results, write_outputs
from .nested_task import run_task

SINGLE_THREAD = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def build_contexts(paths, cfg):
    data, seed = cfg["data"], cfg["seed"]
    frame = pd.read_csv(paths.datasets / data["file"], index_col=0)
    y = frame[data["target"]].astype(int)
    stage = frame[data["stage"]].astype(str).map({s: i for i, s in enumerate(data["stage_order"])})
    X = frame.drop(columns=[data["target"], *data["drop"]])
    if cfg["preprocess"]["drop_control_probes"]:
        X = drop_control_probes(X)

    nested, contexts = cfg["nested"], {}
    for rep in range(nested["repeats"]):
        splits = StratifiedGroupKFold(nested["outer_splits"], shuffle=True, random_state=seed + rep)
        for fold, (train_idx, valid_idx) in enumerate(splits.split(X, y, frame[data["group"]])):
            columns = candidate_columns(X.iloc[train_idx], cfg["preprocess"]["top_variance_k"])
            contexts[f"r{rep}f{fold}"] = {
                "rep": rep, "fold": fold,
                "X_train": X.iloc[train_idx][columns], "y_train": y.iloc[train_idx],
                "X_eval": X.iloc[valid_idx][columns], "y_eval": y.iloc[valid_idx],
                "stage_train": stage.iloc[train_idx].to_numpy(), "stage_eval": stage.iloc[valid_idx].to_numpy(),
            }
    return contexts


def task_kind(key):
    kind = key.split("/")[1]
    return kind if kind in ("baselines", "filters") else "scheme"


def run_grouped_nested(paths, cfg, run):
    set_seed(cfg["seed"])
    contexts = build_contexts(paths, cfg)
    all_kinds = [*cfg["selection"]["schemes"], "baselines", *(["filters"] if "filters" in cfg else [])]
    kinds = cfg["nested"].get("kinds", all_kinds)
    pending = {}
    for name, context in contexts.items():
        for kind in kinds:
            index = all_kinds.index(kind)
            key = f"{name}/{kind}"
            if key not in run.state.done:
                pending[key] = {
                    **context, "cfg": cfg, "context": name, "kind": kind,
                    "seed": cfg["seed"] + 1000 * context["rep"] + 100 * context["fold"] + 10 * index,
                    "file": run.models / f"{name}__{kind}.joblib",
                }

    workers = cfg["nested"]["workers"]
    eta = Eta([task_kind(key) for key in pending], workers)
    total = len(contexts) * len(kinds)
    run.log.info("start: %d of %d tasks pending, %d workers", len(pending), total, workers)
    for variable in SINGLE_THREAD:
        os.environ[variable] = "1"

    failed = []
    bar = tqdm(total=len(pending), desc="tasks", bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}] {postfix}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_task, payload): key for key, payload in pending.items()}
        for future in as_completed(futures):
            key = futures[future]
            bar.update()
            try:
                _, _, seconds = future.result()
            except Exception as error:
                failed.append(key)
                run.log.exception("failed %s", key)
                tqdm.write(f"failed: {key}: {error}")
                continue
            run.state.mark(key)
            eta.finish(task_kind(key), seconds)
            bar.set_postfix_str(eta.text())
            run.log.info("done %s in %.1f min; %s", key, seconds / 60, eta.text())
    bar.close()
    if failed:
        raise RuntimeError(f"{len(failed)} tasks failed: {failed}; re-run with --resume to continue")

    results = load_results(run, contexts, kinds)
    write_outputs(results, cfg, run)
    run.log.info("done all")
