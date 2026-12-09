import json
from pathlib import Path


class State:
    def __init__(self, file):
        self.file = Path(file)
        self.done = set()
        if self.file.exists():
            lines = self.file.read_text(encoding="utf-8-sig").splitlines()
            self.done = {json.loads(line)["unit"] for line in lines if line.strip()}

    def mark(self, unit):
        with self.file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"unit": unit}) + "\n")
        self.done.add(unit)
