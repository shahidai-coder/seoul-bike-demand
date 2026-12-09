"""Time-feature extraction used INSIDE the pipeline.

Must be a top-level, importable function (not a lambda): joblib pickles a
reference to `src.features.add_time_features`, and the web app must be able
to import that same name when it unpickles the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_time_features(X: pd.DataFrame) -> pd.DataFrame:
    """Derive calendar features from the raw `date` column, then drop it.

    - month_sin / month_cos: cyclical month. Chosen over one-hot month because
      the chronological split means Oct/Nov never occur in training; one-hot
      would encode them as all-zeros. On the circle, Nov sits next to Dec
      (which IS in training), so the model can still place it sensibly.
    - day_of_week (0=Mon..6=Sun, categorical) and is_weekend (binary): weekday
      commute peaks vs weekend leisure demand look very different in EDA.
    - hour stays as-is and is one-hot encoded later (see pipeline.py).

    Stateless: uses no statistics from the data, so it cannot leak.
    """
    X = X.copy()
    d = pd.to_datetime(X["date"])
    month = d.dt.month
    X["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    X["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    X["day_of_week"] = d.dt.dayofweek
    X["is_weekend"] = (X["day_of_week"] >= 5).astype(int)
    return X.drop(columns=["date"])
