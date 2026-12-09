"""Phase 4 - the single sklearn object that goes from RAW inputs to bikes/hour.

LEAKAGE NOTE (the core answer to "where is the scaler fitted?"):
Every statistic that is *learned* - the imputers' medians/modes, the
StandardScaler's means and stds, the OneHotEncoder's category lists, and the
model itself - lives inside this Pipeline. RandomizedSearchCV clones the
whole pipeline and calls .fit() on each TimeSeriesSplit TRAINING fold only,
so the validation fold never influences those statistics. After the search,
the best pipeline is refit once on the full training set; the test set is
only ever passed to .predict().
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
    # Imputers: the training data has ZERO missing values, so during training
    # they change nothing. They are purely defensive - if the web app (or a
    # future data file) ever sends a NaN, the pipeline fills it with a training
    # median/mode instead of crashing.
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        # Scaling matters for Ridge (penalty is scale-dependent); trees ignore it.
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # handle_unknown="ignore": an unseen category becomes all-zeros instead
        # of raising. All 24 hours, 7 weekdays and both holiday values occur in
        # training, so in practice this is also defensive.
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("cat", categorical, CATEGORICAL_COLS),
    ])


def build_pipeline(model) -> TransformedTargetRegressor:
    """Raw DataFrame -> predicted bikes/hour.

    The target is modelled as log1p(count) because it is right-skewed and its
    spread grows with its level (EDA). TransformedTargetRegressor applies
    expm1 to predictions automatically, so .predict() returns bikes, and every
    metric computed on its output is in ORIGINAL bike units.
    """
    regressor = Pipeline([
        # validate=False keeps the DataFrame (column names) flowing through.
        ("features", FunctionTransformer(add_time_features, validate=False)),
        ("prep", build_preprocessor()),
        ("model", model),
    ])
    return TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1,
        check_inverse=False,  # expm1 is the exact inverse of log1p
    )


class HourMeanBaseline(BaseEstimator, RegressorMixin):
    """Naive seasonal baseline: predict the TRAINING mean for that hour of day.

    Written as an sklearn estimator so it is cross-validated and tested in
    exactly the same way as the real models. It is the bar to beat: a model
    that cannot beat "same as the average for this hour" adds nothing.
    """

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        hours = np.asarray(X["hour"])
        self.global_mean_ = float(y.mean())
        self.hour_means_ = {int(h): float(y[hours == h].mean()) for h in np.unique(hours)}
        return self

    def predict(self, X):
        return np.array([self.hour_means_.get(int(h), self.global_mean_) for h in X["hour"]])
