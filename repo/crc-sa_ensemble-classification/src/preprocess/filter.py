import pandas as pd
from ikn_library.microarray import top_variance
from sklearn.preprocessing import MinMaxScaler


def top_variance_filter(X_train, X_test, k):
    X_train_tv = top_variance(X_train, k=k)
    return X_train_tv, X_test.loc[:, X_train_tv.columns].copy()


def candidate_columns(X_train, k):
    scaled = pd.DataFrame(
        MinMaxScaler().fit_transform(X_train), index=X_train.index, columns=X_train.columns
    )
    return list(top_variance(scaled, k=k).columns)


def drop_control_probes(X):
    return X.loc[:, ~X.columns.str.startswith("AFFX")]
