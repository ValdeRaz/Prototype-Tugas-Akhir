import pandas as pd
from sklearn.model_selection import GridSearchCV, cross_val_score


def resolve_grid(grid, y):
    balance = float((y == 0).sum() / (y == 1).sum())
    return {
        name: [balance if isinstance(value, str) and value == "balance" else value for value in values]
        for name, values in grid.items()
    }


def prefix_grid(grid, step="clf"):
    return {f"{step}__{name}": values for name, values in grid.items()}


def tune(estimator, grid, X, y, cv, scoring, n_jobs):
    search = GridSearchCV(
        estimator, grid, cv=cv, scoring=scoring, n_jobs=n_jobs, return_train_score=False
    )
    search.fit(X, y)
    best = pd.DataFrame(search.cv_results_).iloc[search.best_index_]
    return search.best_estimator_, float(best["mean_test_score"]), float(best["std_test_score"]), search.best_params_


def cv_stats(estimator, X, y, cv, scoring, n_jobs):
    scores = cross_val_score(estimator, X, y, cv=cv, scoring=scoring, n_jobs=n_jobs)
    return float(scores.mean()), float(scores.std())
