import pandas as pd
from imblearn.over_sampling import SMOTE


def smote_resample(X, y, seed, k_neighbors=5):
    y = pd.Series(y).reset_index(drop=True)
    X = pd.DataFrame(X).reset_index(drop=True)
    minority = int(y.value_counts().min())
    if minority < 2:
        return X, y
    sampler = SMOTE(random_state=seed, k_neighbors=min(k_neighbors, minority - 1))
    X_res, y_res = sampler.fit_resample(X, y)
    return pd.DataFrame(X_res, columns=X.columns), pd.Series(y_res, name=y.name)
