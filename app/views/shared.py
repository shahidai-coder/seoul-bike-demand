"""Constants and session-state helpers shared by several pages."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

from app import utils

GITHUB_URL = "https://github.com/shahidai-coder/seoul-bike-demand"
DATASET_URL = "https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand"
DOI_URL = "https://doi.org/10.24432/C5F62R"
AUTHOR = "Neural Avengers"
PAGES: dict = {}   # filled by streamlit_app.py so pages can link to each other with st.page_link

MODEL_LABELS = {"dummy_mean": "Dummy (mean)", "naive_hour_mean": "Naive hour-of-day mean",
                "ridge": "Ridge", "random_forest": "Random Forest",
                "hist_gradient_boosting": "HistGradientBoosting"}
FEATURE_LABELS = {"date": "Date (month, weekday)", "hour": "Hour", "temperature": "Temperature",
                  "humidity": "Humidity", "wind_speed": "Wind speed", "visibility": "Visibility",
                  "dew_point_temperature": "Dew point", "solar_radiation": "Solar radiation",
                  "rainfall": "Rainfall", "snowfall": "Snowfall", "holiday": "Holiday"}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

INPUT_FIELDS = ["temperature", "humidity", "wind_speed", "visibility", "dew_point_temperature",
                "solar_radiation", "rainfall", "snowfall"]
FMT = {"temperature": "%.1f", "humidity": "%.0f", "wind_speed": "%.1f", "visibility": "%.0f",
       "dew_point_temperature": "%.1f", "solar_radiation": "%.2f", "rainfall": "%.1f", "snowfall": "%.1f"}
STEP = {"temperature": 0.5, "humidity": 1.0, "wind_speed": 0.1, "visibility": 10.0,
        "dew_point_temperature": 0.5, "solar_radiation": 0.05, "rainfall": 0.5, "snowfall": 0.1}
# Physical limits for slider bounds (sliders extend a bit beyond the training
# range so the out-of-range warning can actually be triggered).
PHYSICAL = {"humidity": (0, 100), "wind_speed": (0, None), "visibility": (0, 2000),
            "solar_radiation": (0, None), "rainfall": (0, None), "snowfall": (0, None)}


def slider_bounds(field: str, stats: dict) -> tuple[float, float]:
    lo, hi = stats[field]["min"], stats[field]["max"]
    pad = 0.15 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    plo, phi = PHYSICAL.get(field, (None, None))
    if plo is not None:
        lo = max(lo, plo)
    if phi is not None:
        hi = min(hi, phi)
    s = STEP[field]
    return float(np.floor(lo / s) * s), float(np.ceil(hi / s) * s)


def init_state(meta: dict):
    """Runs once per session. Starts from a realistic preset rather than raw
    training medians: medians mix day and night (median solar radiation is
    0.02 MJ/m², i.e. night-time), which would be an odd first impression.
    Slider RANGES still come from the training data in model_meta.json."""
    if st.session_state.get("_init"):
        return
    stats = meta["feature_stats_train"]
    p = utils.PRESETS["Warm September afternoon"]
    st.session_state["in_date"], st.session_state["in_hour"] = p["date"], p["hour"]
    for f in INPUT_FIELDS:
        st.session_state[f"in_{f}"] = float(p.get(f, stats[f]["median"]))
    st.session_state["in_holiday"] = False
    st.session_state["in_auto_dew"] = True
    for tag, name in [("A", "Sunny summer evening"), ("B", "Rainy morning commute")]:
        p = utils.PRESETS[name]
        for k in ["date", "hour", "temperature", "humidity", "rainfall", "solar_radiation", "holiday"]:
            st.session_state[f"{tag}_{k}"] = p[k]
    st.session_state["_init"] = True


def apply_preset(name: str):
    """on_click callback: fills the predictor inputs, then a toast confirms."""
    p = utils.PRESETS[name]
    st.session_state["in_date"] = p["date"]
    st.session_state["in_hour"] = p["hour"]
    for f in INPUT_FIELDS:
        if f in p:
            st.session_state[f"in_{f}"] = float(p[f])
    st.session_state["in_holiday"] = p["holiday"]
    st.session_state["in_auto_dew"] = True
    st.toast(f"Loaded the example: {name}")


def current_inputs() -> dict:
    ss = st.session_state
    inp = {"date": ss["in_date"], "hour": int(ss["in_hour"]), "holiday": ss["in_holiday"]}
    for f in INPUT_FIELDS:
        inp[f] = float(ss[f"in_{f}"])
    if ss["in_auto_dew"]:
        inp["dew_point_temperature"] = utils.dew_point(inp["temperature"], inp["humidity"])
    return inp


def month_warning(meta: dict, date) -> str | None:
    m = pd.Timestamp(date).month
    if m in meta["train_months"]:
        return None
    tp = utils.get_csv("test_predictions.csv", parse_dates=["datetime"])
    bias = tp[tp.datetime.dt.month == m].residual.mean()
    name = dt.date(2000, m, 1).strftime("%B")
    extra = (f" On real {name} data held back for testing, it came in <b>{bias:,.0f} bikes an hour too low</b> "
             "on average." if pd.notna(bias) and bias > 0 else "")
    return (f"The model never saw {name} during training.{extra} Read this forecast as a likely underestimate.")
