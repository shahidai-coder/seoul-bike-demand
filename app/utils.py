"""Loading, input building, validation, presets and prediction helpers.

The app NEVER re-implements preprocessing. It builds a DataFrame with exactly
the RAW training columns (src.config.RAW_FEATURES) and hands it to the saved
pipeline, which does feature extraction, imputation, scaling, encoding and
the log-inverse itself.

Pure functions live here (importable by pytest without a Streamlit runtime);
the cached wrappers at the bottom are what the pages call.
"""
from __future__ import annotations

import datetime as dt
import json
import math

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import META_PATH, MODEL_PATH, RAW_FEATURES, RESULTS_DIR, WEATHER_COLS

REQUIRED_FILES = [MODEL_PATH, META_PATH, RESULTS_DIR / "metrics.json",
                  RESULTS_DIR / "model_comparison.csv", RESULTS_DIR / "test_predictions.csv"]

LABELS = {
    "hour": ("Hour of day", "h"), "temperature": ("Temperature", "°C"), "humidity": ("Humidity", "%"),
    "wind_speed": ("Wind speed", "m/s"), "visibility": ("Visibility", "×10 m"),
    "dew_point_temperature": ("Dew point", "°C"), "solar_radiation": ("Solar radiation", "MJ/m²"),
    "rainfall": ("Rainfall", "mm"), "snowfall": ("Snowfall", "cm"),
}

# Presets: realistic, internally consistent values inside the training ranges.
# Dew point is derived from temperature + humidity (Magnus) so it stays physical.
PRESETS = {
    "Sunny summer evening": dict(date=dt.date(2018, 6, 15), hour=18, temperature=27.0, humidity=50,
        wind_speed=2.0, visibility=2000, solar_radiation=0.8, rainfall=0.0, snowfall=0.0, holiday=False),
    "Rainy morning commute": dict(date=dt.date(2018, 7, 10), hour=8, temperature=22.0, humidity=95,
        wind_speed=1.2, visibility=400, solar_radiation=0.1, rainfall=5.0, snowfall=0.0, holiday=False),
    "Snowy winter morning": dict(date=dt.date(2018, 1, 16), hour=8, temperature=-3.0, humidity=85,
        wind_speed=1.0, visibility=300, solar_radiation=0.05, rainfall=0.0, snowfall=2.0, holiday=False),
    "Warm September afternoon": dict(date=dt.date(2018, 9, 6), hour=15, temperature=24.0, humidity=45,
        wind_speed=2.2, visibility=1900, solar_radiation=1.6, rainfall=0.0, snowfall=0.0, holiday=False),
}


# ------------------------------------------------------------------ pure helpers
def missing_files():
    return [p for p in REQUIRED_FILES if not p.exists()]


def load_model():
    return joblib.load(MODEL_PATH)


def load_meta() -> dict:
    return json.loads(META_PATH.read_text())


def dew_point(temp_c: float, humidity: float) -> float:
    """Magnus approximation. Used only to fill a physically consistent INPUT
    value for the user - it is not a model feature transformation."""
    rh = max(float(humidity), 1.0)
    a, b = 17.62, 243.12
    g = math.log(rh / 100) + a * temp_c / (b + temp_c)
    return round(b * g / (a - g), 1)


def build_frame(inputs: dict | list[dict]) -> pd.DataFrame:
    """Dict(s) of user inputs -> DataFrame with the exact RAW training columns."""
    rows = inputs if isinstance(inputs, list) else [inputs]
    recs = []
    for r in rows:
        rec = {c: float(r[c]) for c in WEATHER_COLS}
        rec["date"] = pd.Timestamp(r["date"])
        rec["hour"] = int(r["hour"])
        rec["holiday"] = "Holiday" if r.get("holiday") else "No Holiday"
        recs.append(rec)
    return pd.DataFrame(recs)[RAW_FEATURES]


def complete(inputs: dict) -> dict:
    """Fill dew point from temp+humidity when not given."""
    out = dict(inputs)
    if out.get("dew_point_temperature") is None:
        out["dew_point_temperature"] = dew_point(out["temperature"], out["humidity"])
    return out


def predict(model, inputs: dict | list[dict]) -> np.ndarray:
    """Clip at 0 and round to whole bikes."""
    rows = inputs if isinstance(inputs, list) else [inputs]
    p = model.predict(build_frame([complete(r) for r in rows]))
    return np.clip(np.round(p), 0, None).astype(int)


def predict_day(model, inputs: dict) -> np.ndarray:
    """Same date + weather, all 24 hours, one batched call (fast)."""
    return predict(model, [{**inputs, "hour": h} for h in range(24)])


def sweep(model, inputs: dict, feature: str, stats: dict, n: int = 40):
    """Vary one feature across its TRAINING range, others fixed (PDP-style).
    If temperature or humidity is swept, dew point is re-derived so the
    combination stays physical (unless dew point itself is swept)."""
    lo, hi = stats[feature]["min"], stats[feature]["max"]
    grid = np.arange(24) if feature == "hour" else np.linspace(lo, hi, n)
    rows = []
    for v in grid:
        r = {**inputs, feature: v}
        if feature in ("temperature", "humidity"):
            r["dew_point_temperature"] = None
        rows.append(r)
    return grid, predict(model, rows)


def out_of_range(inputs: dict, stats: dict) -> list[str]:
    msgs = []
    for c in ["hour", *WEATHER_COLS]:
        v = inputs.get(c)
        if v is None or c not in stats:
            continue
        lo, hi = stats[c]["min"], stats[c]["max"]
        if v < lo or v > hi:
            name, unit = LABELS[c]
            msgs.append(f"{name} of {v:g} {unit} is outside anything the model trained on "
                        f"({lo:g} to {hi:g} {unit})")
    return msgs


def demand_level(pred: float, thresholds: dict) -> tuple[str, str]:
    if pred < thresholds["q25"]:
        return "Low", "level-low"
    if pred < thresholds["q50"]:
        return "Moderate", "level-moderate"
    if pred < thresholds["q75"]:
        return "High", "level-high"
    return "Very High", "level-veryhigh"


def typical_for(meta: dict, date, hour: int) -> float:
    key = "weekend" if pd.Timestamp(date).dayofweek >= 5 else "weekday"
    return float(meta["typical_by_hour"][key][int(hour)])


# ------------------------------------------------------------------ cached wrappers
@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def get_meta() -> dict:
    return load_meta()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    return json.loads((RESULTS_DIR / "metrics.json").read_text())


@st.cache_data(show_spinner=False)
def get_csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / name, **kw)


@st.cache_data(show_spinner=False)
def get_overview_facts() -> dict:
    """Descriptive facts from the TRAINING period only (same data the heatmap uses).
    Reading and summarising the data here is exploration, not model preprocessing."""
    from src.cleaning import load_clean
    from src.config import TARGET
    from src.train import chronological_split

    train, _ = chronological_split(load_clean())
    y = train[TARGET]
    dry, wet = y[train.rainfall == 0].mean(), y[train.rainfall > 0].mean()
    snow, nosnow = y[train.snowfall > 0].mean(), y[train.snowfall == 0].mean()
    hol, work = y[train.holiday == "Holiday"].mean(), y[train.holiday != "Holiday"].mean()
    edges = np.arange(-18, 42, 3)
    cut = pd.cut(train.temperature, edges)
    bins = train.groupby(cut, observed=True)[TARGET].agg(["mean", "size"]).reset_index()
    bins = pd.DataFrame({"mid": [iv.mid for iv in bins.temperature], "mean": bins["mean"], "n": bins["size"]})
    bins = bins[bins.n >= 30]  # skip bands with too few hours to mean anything
    top = train.loc[y.idxmax()]
    return {
        "rain_drop_pct": 100 * (1 - wet / dry), "dry": dry, "wet": wet,
        "rain_share_pct": 100 * (train.rainfall > 0).mean(),
        "snow_drop_pct": 100 * (1 - snow / nosnow), "snow": snow,
        "holiday_drop_pct": 100 * (1 - hol / work), "holiday": hol, "workday": work,
        "temp_bins": bins,
        "record": {"count": int(y.max()), "date": top.date, "hour": int(top.hour), "temp": float(top.temperature)},
        "total_rentals": int(y.sum()),
    }
