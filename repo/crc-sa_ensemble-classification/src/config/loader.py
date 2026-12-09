import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    root: Path
    datasets: Path
    models: Path
    analyses: Path
    inferences: Path
    metrics: Path
    parameters: Path
    logs: Path


def load_paths(file):
    file = Path(file).resolve()
    raw = json.loads(file.read_text(encoding="utf-8-sig"))
    root = (file.parent / raw.pop("root")).resolve()
    return Paths(root=root, **{key: root / value for key, value in raw.items()})


def load_experiment(file):
    return json.loads(Path(file).read_text(encoding="utf-8-sig"))
