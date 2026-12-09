from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

MODELS = {
    "RandomForest": RandomForestClassifier,
    "AdaBoost": AdaBoostClassifier,
    "XGBoost": XGBClassifier,
}


def make_model(name, seed, **params):
    return MODELS[name](random_state=seed, **params)


def make_pipeline(name, seed, k_neighbors, **params):
    return Pipeline([
        ("scale", MinMaxScaler()),
        ("smote", SMOTE(random_state=seed, k_neighbors=k_neighbors)),
        ("clf", make_model(name, seed, **params)),
    ])
