import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from ..preprocess import smote_resample


def oof_labels(estimator, X, y, cv, smote_seed=None, k_neighbors=5):
    oof = np.zeros(len(y), dtype=int)
    fold_f1 = []
    for fold, (train_idx, valid_idx) in enumerate(cv.split(X, y)):
        X_fold, y_fold = X.iloc[train_idx], y.iloc[train_idx]
        if smote_seed is not None:
            X_fold, y_fold = smote_resample(X_fold, y_fold, smote_seed + fold, k_neighbors)
        pred = clone(estimator).fit(X_fold, y_fold).predict(X.iloc[valid_idx])
        oof[valid_idx] = pred
        fold_f1.append(f1_score(y.iloc[valid_idx], pred, zero_division=0))
    return oof, np.array(fold_f1)


def oof_proba(estimator, X, y, splits, seed):
    proba = np.zeros(len(y))
    for train_idx, valid_idx in StratifiedKFold(splits, shuffle=True, random_state=seed).split(X, y):
        model = clone(estimator).fit(X.iloc[train_idx], y.iloc[train_idx])
        proba[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
    return proba
