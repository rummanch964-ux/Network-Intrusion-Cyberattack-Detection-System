"""Definitions of the four ML algorithms compared in this project."""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import RANDOM_STATE


def build_model(name: str, task: str, n_classes: int = 2):
    """Return an (unfitted) estimator for the given algorithm and task."""
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            criterion="gini", max_depth=30, min_samples_leaf=2, random_state=RANDOM_STATE
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=150, max_depth=None, min_samples_leaf=1, n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if name == "SVM":
        # Network-flow features are extremely heavy-tailed; a quantile transform
        # to a normal distribution works far better for an RBF kernel than plain
        # standardisation.
        return Pipeline([
            ("scaler", QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                           subsample=200_000, random_state=RANDOM_STATE)),
            ("svc", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True,
                        cache_size=1000, random_state=RANDOM_STATE)),
        ])
    if name == "XGBoost":
        params = dict(
            n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.9,
            colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE,
        )
        if task == "binary":
            params.update(objective="binary:logistic", eval_metric="logloss")
        else:
            params.update(objective="multi:softprob", num_class=n_classes, eval_metric="mlogloss")
        return XGBClassifier(**params)
    raise ValueError(f"Unknown model: {name}")


def fit_model(model, X, y, sample_weight=None):
    """Fit any of the models, routing sample weights correctly for pipelines."""
    if isinstance(model, Pipeline):
        last = model.steps[-1][0]
        return model.fit(X, y, **{f"{last}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)
