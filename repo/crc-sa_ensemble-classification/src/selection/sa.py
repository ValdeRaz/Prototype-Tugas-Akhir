from ikn_library import Task
from ikn_library.algorithms import SimulatedAnnealing
from ikn_library.problems import FeatureSelectionProblem


def resolve_cooling(spec, max_iters, initial_temperature, final_temperature):
    if not isinstance(spec, dict):
        return spec
    reach = spec["reach"] * max_iters
    return (final_temperature / initial_temperature) ** (1.0 / reach)


def select_features(X, y, estimator, cv, cfg, cooling, seed):
    problem = FeatureSelectionProblem(
        X.values, y, estimator=estimator, cv=cv, scoring=cfg["scoring"], alpha=cfg["alpha"]
    )
    task = Task(problem=problem, max_iters=cfg["max_iters"])
    annealer = SimulatedAnnealing(
        initial_temperature=cfg["initial_temperature"],
        cooling=cooling,
        step_size=cfg["step_size"],
        seed=seed,
    )
    best_x, best_fitness = annealer.run(task)
    iters, values = task.convergence_data()[:2]
    convergence = [[float(i) for i in iters], [float(v) for v in values]]
    return problem.feature_mask(best_x), float(best_fitness), convergence
