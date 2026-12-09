import json

import pandas as pd
import streamlit as st

from app import charts, components as ui, utils
from src.config import RESULTS_DIR


def _fold_info():
    sp = json.loads((RESULTS_DIR / "split_info.json").read_text())
    t0 = pd.Timestamp(sp["train_start"])
    d = lambda s: (pd.Timestamp(s) - t0).days
    test = (d(sp["test_start"]), d(sp["test_end"]) + 1)
    return [{"train": (d(f["train_start"]), d(f["train_end"])), "val": (d(f["val_start"]), d(f["val_end"]) + 1),
             "test": test} for f in sp["cv_folds"]], sp


def render():
    st.markdown("## 🧠 How It Works")

    st.markdown("### 1 · Seven data traps, and what was done about each")
    traps = [
        ("Wrong target in UCI metadata", "<code>ucimlrepo</code> labels <i>Functioning Day</i> as the target. The real target "
         "is <i>Rented Bike Count</i>, so the raw CSV is loaded directly and the target set explicitly."),
        ("File encoding", "The header contains a Latin-1 degree sign (byte 0xB0) that crashes UTF-8 reading. "
         "Read with <code>encoding='latin-1'</code>, columns renamed to snake_case."),
        ("Day-first dates", "Dates look like 01/12/2017 = 1 December. Parsed with an explicit <code>%d/%m/%Y</code> "
         "format; verified range 2017-12-01 → 2018-11-30."),
        ("Non-functioning hours", "295 hours when the system was down all have 0 rentals. They describe "
         "outages, not demand, so they are dropped before modelling."),
        ("Time-series leakage", "Neighbouring hours are near-duplicates (lag-1 autocorrelation 0.90). "
         "The split is chronological, never shuffled, and CV uses TimeSeriesSplit."),
        ("No lag features", "Last hour's rentals are not used: a user planning ahead doesn't know them. Every "
         "input is knowable in advance — date, hour, forecast weather, holiday."),
        ("Collinearity", "Dew point ≈ f(temperature, humidity), r = 0.91 with temperature — it matters for "
         "Ridge coefficients, not for trees. Seasons is a function of month, so only month is kept."),
    ]
    c = st.columns(2)
    for i, (t, d) in enumerate(traps):
        with c[i % 2]:
            st.markdown(f'<div class="card" style="margin-bottom:.8rem"><div class="panel-title">{i + 1}. {t}'
                        f'</div><div style="color:#B9C3D9;font-size:.92rem">{d}</div></div>',
                        unsafe_allow_html=True)

    st.markdown("### 2 · Why a chronological split and TimeSeriesSplit")
    folds, sp = _fold_info()
    st.plotly_chart(charts.cv_folds_animation(folds), width="stretch")
    st.markdown(
        "A random split would put 08:00 in the test set and 07:00 and 09:00 in training — the model would "
        "look excellent by copying neighbours. Instead the **last ~20% of the year is held out** "
        f"({sp['test_start']} → {sp['test_end']}). Inside training, **TimeSeriesSplit** grows the training "
        "window forward and always validates on the *next* block, so every validation score is a genuine "
        "forecast of the future.")
    ui.warn("Honest limitation: with one year of data, the autumn test months have no earlier autumn in "
            "training. Temperature and solar radiation carry some of the seasonal signal, but not all of it.")

    st.markdown("### 3 · Why the pipeline prevents leakage")
    st.markdown(
        "Everything that is *learned* from data — imputer medians, scaler means and stds, one-hot categories, "
        "and the model — lives inside **one scikit-learn Pipeline**. During cross-validation that pipeline is "
        "cloned and fitted on each **training fold only**, so validation rows never influence the scaler. "
        "The app loads the same fitted object and sends raw inputs, so there is no second copy of the "
        "preprocessing that could drift.")
    with st.expander("Pipeline structure (technical)"):
        st.code("""TransformedTargetRegressor(func=log1p, inverse_func=expm1,
  regressor=Pipeline([
    ("features", FunctionTransformer(add_time_features)),   # month sin/cos, day_of_week, is_weekend
    ("prep", ColumnTransformer([
        ("num", [SimpleImputer(median), StandardScaler()],   weather + month_sin/cos + is_weekend),
        ("cat", [SimpleImputer(most_frequent), OneHotEncoder(handle_unknown="ignore")],
                                                            hour, day_of_week, holiday)])),
    ("model", HistGradientBoostingRegressor(...))]))""", language="python")
        st.markdown("- **Imputers**: the data has no missing values, so in training they do nothing. They are "
                    "defensive, for app inputs.\n"
                    "- **Hour one-hot**: weekday demand has two peaks; a single sin/cos wave can't represent "
                    "that for a linear model. All 24 hours appear in training.\n"
                    "- **Month cyclical**: Oct/Nov never occur in training; one-hot would make them all-zero "
                    "columns, while sin/cos places November next to December.")

    st.markdown("### 4 · Why a log-transformed target")
    st.markdown("Rentals are right-skewed (skew 1.14) and errors grow with demand: being 200 bikes off at "
                "3,000 is fine, at 100 it isn't. The model learns `log1p(count)`; predictions are converted "
                "back with `expm1`. **All reported errors are in real bikes/hour.**")
    with st.expander("Why MAE as the selection metric?"):
        st.markdown("MAE is in bikes/hour and easy to interpret (\"off by ~280 bikes per hour on average\"). "
                    "RMSE is also reported; it punishes the big misses at peak hours more.")
