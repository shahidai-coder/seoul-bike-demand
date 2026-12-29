"""The sklearn pipeline: raw inputs in, bikes per hour out.

The imputers, scaler and encoder are inside the pipeline, so each CV fold fits
them on its own training part and nothing leaks from the validation part.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_COLS, NUMERIC_COLS
from src.features import add_time_features


def build_preprocessor() -> ColumnTransformer:
    # there are no missing values in the data, this is only for bad input from the app
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        # Ridge needs scaling, the tree models do not care
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # unknown category -> zeros instead of an error
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("cat", categorical, CATEGORICAL_COLS),
    ])


def build_pipeline(model) -> TransformedTargetRegressor:
    """Wrap a model with the feature and preprocessing steps.

    The target is skewed, so it is trained on log1p. Predictions are converted
    back, which means all scores are in bikes.
    """
    regressor = Pipeline([
        # validate=False keeps it a DataFrame
        ("features", FunctionTransformer(add_time_features, validate=False)),
        ("prep", build_preprocessor()),
        ("model", model),
    ])
    return TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1,
        check_inverse=False,  # expm1 is the exact inverse of log1p
    )


class HourMeanBaseline(BaseEstimator, RegressorMixin):
    """Predicts the average training demand for that hour.

    It has fit/predict like any sklearn model, so it goes through the same CV.
    """

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        hours = np.asarray(X["hour"])
        self.global_mean_ = float(y.mean())
        self.hour_means_ = {int(h): float(y[hours == h].mean()) for h in np.unique(hours)}
        return self

    def predict(self, X):
        return np.array([self.hour_means_.get(int(h), self.global_mean_) for h in X["hour"]])
