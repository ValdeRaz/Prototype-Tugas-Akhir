import time
import warnings

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.preprocessing import MinMaxScaler

from ..ensemble import CappedEnsembleWeightProblem, optimize_weights
from ..selection import resolve_cooling, select_features
from ..train import make_pipeline, oof_proba, prefix_grid, resolve_grid, tune
from ..utils import set_seed


FILTERS = {"anova": ("AnovaTopK", f_classif), "mutual_info": ("MutualInfoTopK", mutual_info_classif)}


def _cached(payload, name, compute):
    part = payload["file"].with_name(f"{payload['file'].stem}.{name.replace('/', '-')}.part")
    if part.exists():
        return joblib.load(part)  # written by this task in an earlier attempt
    value = compute()
    joblib.dump(value, part)
    return value


def _cv(cfg, seed):
    return RepeatedStratifiedKFold(n_splits=cfg["cv"]["splits"], n_repeats=cfg["cv"]["repeats"], random_state=seed)


def _pipeline(cfg, model, seed):
    fixed = cfg["tuning"].get("fixed", {}).get(model, {})
    return make_pipeline(model, seed, cfg["preprocess"]["smote_k_neighbors"], **fixed)


def _fit_predict(cfg, model, seed, X, y, X_eval, cv):
    grid = prefix_grid(resolve_grid(cfg["tuning"]["models"][model], y))
    tuned, mean, std, params = tune(_pipeline(cfg, model, seed), grid, X, y, cv, cfg["tuning"]["scoring"], cfg["n_jobs"])
    return tuned, {"cv": (mean, std), "params": params,
                   "label": tuned.predict(X_eval), "score": tuned.predict_proba(X_eval)[:, 1]}


def _scheme_model(payload, index, model, cooling, cv_select, cv_tune):
    cfg, seed = payload["cfg"], payload["seed"]
    sel, ens = cfg["selection"], cfg["ensemble"]
    X, y, X_eval = payload["X_train"], payload["y_train"], payload["X_eval"]
    model_seed = seed + index
    mask, fitness, convergence = select_features(
        X, y, _pipeline(cfg, model, model_seed), cv_select, sel, cooling, model_seed
    )
    X_sel = X.loc[:, mask]
    tuned, fit = _fit_predict(cfg, model, model_seed, X_sel, y, X_eval.loc[:, mask], cv_tune)
    unit = {
        "features": list(X_sel.columns), "fitness": fitness, "convergence": convergence,
        "cooling": cooling, "best_params": fit["params"], "inner_cv": fit["cv"],
        "oof_proba": oof_proba(tuned, X_sel, y, ens["oof_splits"], seed + 19), "fitted": tuned,
    }
    return unit, (fit["label"], fit["score"])


def run_scheme(payload):
    cfg, scheme, seed = payload["cfg"], payload["kind"], payload["seed"]
    sel, ens = cfg["selection"], cfg["ensemble"]
    y = payload["y_train"]
    cooling = resolve_cooling(sel["schemes"][scheme], sel["max_iters"], sel["initial_temperature"], sel["final_temperature"])
    cv_select, cv_tune = _cv(cfg, seed + 7), _cv(cfg, seed + 13)

    units, predictions = {}, {}
    for index, model in enumerate(cfg["tuning"]["models"]):
        units[model], predictions[model] = _cached(
            payload, model, lambda: _scheme_model(payload, index, model, cooling, cv_select, cv_tune)
        )

    models = list(units)
    P = np.column_stack([units[m]["oof_proba"] for m in models])
    P_eval = np.column_stack([predictions[m][1] for m in models])
    ens_cooling = resolve_cooling(sel["schemes"][scheme], ens["max_iters"], ens["initial_temperature"], ens["final_temperature"])
    best = None
    for threshold in ens["thresholds"]:
        problem = CappedEnsembleWeightProblem(P, y, metric="f1", threshold=threshold)
        problem.max_cap = ens["max_cap"]
        raw = optimize_weights(problem, ens_cooling, ens["max_iters"], ens["initial_temperature"], seed + 23)
        weights = problem.weights(raw)
        inner_f1 = f1_score(y, (P @ weights >= threshold).astype(int), zero_division=0)
        if best is None or inner_f1 > best[0]:
            best = (inner_f1, threshold, weights)
    inner_f1, threshold, weights = best

    labels = np.column_stack([predictions[m][0] for m in models])
    predictions["MajorityVoting"] = ((labels.mean(axis=1) >= 0.5).astype(int), labels.mean(axis=1))
    predictions["SoftVoting"] = ((P_eval.mean(axis=1) >= 0.5).astype(int), P_eval.mean(axis=1))
    predictions["WeightedEnsemble"] = ((P_eval @ weights >= threshold).astype(int), P_eval @ weights)
    return {
        "scheme": scheme, "units": units, "models": models, "weights": weights,
        "threshold": threshold, "ensemble_inner_f1": inner_f1,
        "predictions": {(scheme, m): v for m, v in predictions.items()},
    }


def _baseline_model(payload, model, index, columns):
    cfg, seed = payload["cfg"], payload["seed"]
    X, y, X_eval = payload["X_train"], payload["y_train"], payload["X_eval"]
    if columns is None:
        columns = list(np.random.default_rng(seed + 101 + index).choice(
            X.columns, int(round(cfg["baselines"]["random_mask_fraction"] * X.shape[1])), replace=False
        ))
    tuned, fit = _fit_predict(cfg, model, seed + index, X[columns], y, X_eval[columns], _cv(cfg, seed + 13))
    return (fit["label"], fit["score"]), {"params": fit["params"], "columns": columns, "fitted": tuned}


def _l1_logreg(payload):
    cfg, seed = payload["cfg"], payload["seed"]
    X, y, X_eval = payload["X_train"], payload["y_train"], payload["X_eval"]
    logreg = Pipeline([
        ("scale", MinMaxScaler()),
        ("smote", SMOTE(random_state=seed, k_neighbors=cfg["preprocess"]["smote_k_neighbors"])),
        ("clf", LogisticRegression(penalty="l1", solver="liblinear", max_iter=2000, random_state=seed)),
    ])
    search = GridSearchCV(logreg, {"clf__C": cfg["baselines"]["l1_c"]}, cv=_cv(cfg, seed + 13),
                          scoring=cfg["tuning"]["scoring"], n_jobs=cfg["n_jobs"])
    search.fit(X, y)
    return (search.predict(X_eval), search.predict_proba(X_eval)[:, 1]), {
        "params": search.best_params_, "columns": list(X.columns), "fitted": search.best_estimator_}


def run_baselines(payload):
    cfg = payload["cfg"]
    all_columns = list(payload["X_train"].columns)
    predictions, fits = {}, {}
    for index, model in enumerate(cfg["tuning"]["models"]):
        for reference, columns in (("NoSelection", all_columns), ("RandomMask", None)):
            name = f"{reference}/{model}"
            predictions[("-", name)], fits[name] = _cached(
                payload, name, lambda: _baseline_model(payload, model, index, columns)
            )
    predictions[("-", "L1LogReg")], fits["L1LogReg"] = _cached(payload, "L1LogReg", lambda: _l1_logreg(payload))

    stage = LogisticRegression(class_weight="balanced").fit(payload["stage_train"].reshape(-1, 1), payload["y_train"])
    stage_eval = payload["stage_eval"].reshape(-1, 1)
    predictions[("-", "StageOnly")] = (stage.predict(stage_eval), stage.predict_proba(stage_eval)[:, 1])
    fits["StageOnly"] = {"params": {"class_weight": "balanced"}, "columns": ["stage"], "fitted": stage}
    return {"scheme": "-", "units": {}, "predictions": predictions, "fits": fits}


def _filter_columns(payload, method):
    X, y = payload["X_train"], payload["y_train"]
    score = FILTERS[method][1]
    if method == "mutual_info":
        score = lambda X_, y_: mutual_info_classif(X_, y_, random_state=payload["seed"])
    k = int(round(payload["cfg"]["filters"]["fraction"] * X.shape[1]))
    selector = SelectKBest(score, k=k).fit(MinMaxScaler().fit_transform(X), y)
    return list(X.columns[selector.get_support()])


def run_filters(payload):
    cfg = payload["cfg"]
    predictions, fits = {}, {}
    for method in cfg["filters"]["methods"]:
        columns = _filter_columns(payload, method)
        for index, model in enumerate(cfg["tuning"]["models"]):
            name = f"{FILTERS[method][0]}/{model}"
            predictions[("-", name)], fits[name] = _cached(
                payload, name, lambda: _baseline_model(payload, model, index, columns)
            )
    return {"scheme": "-", "units": {}, "predictions": predictions, "fits": fits}


def run_task(payload):
    started = time.perf_counter()
    warnings.filterwarnings("ignore")
    set_seed(payload["seed"])
    runner = {"baselines": run_baselines, "filters": run_filters}.get(payload["kind"], run_scheme)
    result = runner(payload)
    result.update(
        context=payload["context"], rep=payload["rep"], fold=payload["fold"],
        eval_index=list(payload["X_eval"].index), y_eval=payload["y_eval"].to_numpy(),
    )
    joblib.dump(result, payload["file"])
    for part in payload["file"].parent.glob(f"{payload['file'].stem}.*.part"):
        part.unlink()
    return payload["context"], payload["kind"], time.perf_counter() - started
