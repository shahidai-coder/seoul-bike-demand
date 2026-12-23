"""Run from the project root:  pytest"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

from src.cleaning import load_clean  # noqa: E402
from src.config import MODEL_PATH, RAW_FEATURES, TARGET  # noqa: E402
from src.pipeline import build_pipeline  # noqa: E402
from src.train import chronological_split  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return load_clean()


def test_pipeline_fits_small_slice_and_predicts_non_negative(df):
    small = df.iloc[:600]
    pipe = build_pipeline(HistGradientBoostingRegressor(max_iter=50, random_state=0))
    pipe.fit(small[RAW_FEATURES], small[TARGET])
    preds = pipe.predict(df.iloc[600:700][RAW_FEATURES])
    assert preds.shape == (100,)
    # expm1 of a log-scale prediction is always > -1; counts must not go meaningfully negative
    assert (preds >= 0).all()


def test_train_strictly_before_test(df):
    train, test = chronological_split(df)
    assert train["date"].max() < test["date"].min()
    assert len(train) + len(test) == len(df)


def test_saved_model_loads_and_predicts_raw_row(df):
    import joblib
    assert MODEL_PATH.exists(), "run `python -m src.train` first"
    model = joblib.load(MODEL_PATH)
    row = df.iloc[[0]][RAW_FEATURES]          # raw columns only, no manual preprocessing
    pred = model.predict(row)
    assert pred.shape == (1,) and np.isfinite(pred).all()


def test_app_utils_predict_every_preset():
    from app import utils
    model = utils.load_model()
    for name, preset in utils.PRESETS.items():
        p = utils.predict(model, preset)
        assert p.shape == (1,) and p[0] >= 0, name
        day = utils.predict_day(model, preset)
        assert day.shape == (24,) and (day >= 0).all(), name


def test_rain_lowers_the_evening_forecast(df):
    import joblib
    model = joblib.load(MODEL_PATH)
    evening = df[(df["hour"] == 18) & (df["rainfall"] == 0)][RAW_FEATURES]
    rainy = evening.assign(rainfall=5.0)   # change only the rain
    assert model.predict(rainy).mean() < model.predict(evening).mean()
