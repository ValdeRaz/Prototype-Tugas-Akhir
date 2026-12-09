from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .logger import get_logger
from .state import State


@dataclass(frozen=True)
class Run:
    id: str
    models: Path
    analyses: Path
    inferences: Path
    metrics: Path
    parameters: Path
    state: State
    log: object


def new_run_id(name):
    return f"{name}_{datetime.now():%Y%m%d-%H%M}"


def latest_run_id(paths, name):
    runs = sorted(p.name for p in paths.analyses.glob(f"{name}_*") if (p / "state.jsonl").exists())
    if not runs:
        raise SystemExit(f"no earlier run of '{name}' to resume")
    return runs[-1]


def open_run(paths, run_id):
    dirs = {
        "models": paths.models / run_id,
        "analyses": paths.analyses / run_id,
        "inferences": paths.inferences / run_id,
        "metrics": paths.metrics / run_id,
        "parameters": paths.parameters / run_id,
    }
    for folder in [*dirs.values(), paths.logs]:
        folder.mkdir(parents=True, exist_ok=True)
    return Run(
        id=run_id,
        state=State(dirs["analyses"] / "state.jsonl"),
        log=get_logger(paths.logs / f"{run_id}.log"),
        **dirs,
    )
