from collections import defaultdict
from datetime import datetime, timedelta


class Eta:
    """Remaining time from the mean duration of finished tasks of the same kind."""

    def __init__(self, kinds, workers):
        self.pending = list(kinds)
        self.workers = workers
        self.seconds = defaultdict(list)

    def finish(self, kind, seconds):
        self.seconds[kind].append(seconds)
        self.pending.remove(kind)

    def remaining(self):
        seen = [s for values in self.seconds.values() for s in values]
        if not seen:
            return None
        overall = sum(seen) / len(seen)
        mean = {k: sum(v) / len(v) for k, v in self.seconds.items()}
        total = sum(mean.get(kind, overall) for kind in self.pending)
        return timedelta(seconds=total / self.workers)

    def text(self):
        left = self.remaining()
        if left is None:
            return "eta -"
        done_at = datetime.now() + left
        hours, rest = divmod(int(left.total_seconds()), 3600)
        return f"left {hours}h{rest // 60:02d}m, ends {done_at:%H:%M}"
