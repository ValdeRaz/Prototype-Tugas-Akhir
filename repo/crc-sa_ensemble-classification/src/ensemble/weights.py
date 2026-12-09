import numpy as np
from ikn_library import Task
from ikn_library.algorithms import SimulatedAnnealing
from ikn_library.ensemble import EnsembleWeightProblem


def cap_weights(w, max_cap):
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    if w.sum() == 0:
        return np.full(len(w), 1.0 / len(w))
    w = w / w.sum()
    for _ in range(10):
        if w.max() <= max_cap:
            break
        excess = float(np.clip(w - max_cap, 0.0, None).sum())
        w = np.minimum(w, max_cap)
        free = w < max_cap
        if free.any():
            w[free] += excess / free.sum()
        w = w / w.sum()
    return w


class CappedEnsembleWeightProblem(EnsembleWeightProblem):
    max_cap = 0.45

    def weights(self, x):
        return cap_weights(super().weights(x), self.max_cap)


def optimize_weights(problem, cooling, max_iters, initial_temperature, seed):
    task = Task(problem=problem, max_iters=max_iters)
    best_x, _ = SimulatedAnnealing(
        initial_temperature=initial_temperature, cooling=cooling, seed=seed
    ).run(task)
    return best_x
