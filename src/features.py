"""Time features used inside the pipeline.

Keep add_time_features as a normal top-level function. joblib saves it by name,
so a lambda would break loading the model in the app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_time_features(X: pd.DataFrame) -> pd.DataFrame:
    """Turn the date into month, weekday and weekend columns.

    Month is sin/cos because October and November are not in the training data.
    One-hot would make them all zeros, while on a circle November is still
    close to December. Hour is left alone here and one-hot encoded later.
    """
    X = X.copy()
    d = pd.to_datetime(X["date"])
    month = d.dt.month
    X["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    X["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    X["day_of_week"] = d.dt.dayofweek
    X["is_weekend"] = (X["day_of_week"] >= 5).astype(int)
    return X.drop(columns=["date"])
