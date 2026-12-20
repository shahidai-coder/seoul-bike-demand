import json

import pandas as pd
import streamlit as st

from app import charts, components as ui
from src.config import RESULTS_DIR

TRAPS = [
    ("The listed target is wrong",
     "The dataset's own metadata names <code>Functioning Day</code> as the thing to predict. The real target is "
     "<code>Rented Bike Count</code>, so I read the raw file and set it myself."),
    ("The file isn't UTF-8",
     "The header's degree sign is stored as a single Latin-1 byte, which breaks the default reader. Reading it "
     "as Latin-1 fixes that, and the columns are renamed to plain snake_case."),
    ("Dates are day first",
     "01/12/2017 means 1 December. The dates are parsed with an explicit day/month/year format, and the range "
     "was checked: 1 Dec 2017 to 30 Nov 2018."),
    ("Some hours are outages",
     "On 295 hours the system was switched off and every one of them shows zero rentals. That's not low "
     "demand, so those hours are removed before training."),
    ("Neighbouring hours are near copies",
     "Rentals at 8:00 and 9:00 are 90% correlated. Shuffling the data would let the model peek, so the split "
     "follows the calendar and nothing is shuffled."),
    ("No looking at last hour's rentals",
     "Forecasting 9:00 tomorrow from the 8:00 count would need a number that doesn't exist yet. So the model "
     "only uses what you can know in advance: the date, the hour, the weather forecast and holidays."),
    ("Some columns repeat each other",
     "Dew point is mostly temperature plus humidity (correlation 0.91), and season follows from month. Season "
     "is dropped; dew point stays, since it does no harm to tree models."),
]


def _fold_info():
    sp = json.loads((RESULTS_DIR / "split_info.json").read_text())
    t0 = pd.Timestamp(sp["train_start"])
    d = lambda s: (pd.Timestamp(s) - t0).days
    test = (d(sp["test_start"]), d(sp["test_end"]) + 1)
    return [{"train": (d(f["train_start"]), d(f["train_end"])), "val": (d(f["val_start"]), d(f["val_end"]) + 1),
             "test": test} for f in sp["cv_folds"]], sp


def render():
    ui.page_head("Method", "How it works", "The decisions behind the model, in plain language. Technical detail "
                 "is tucked into the expandable sections.")

    ui.section("Seven problems in the data", "Each trap found while exploring the data, and how it was handled.", "01")
    cells = "".join(f'<div class="trap"><div class="k">{i + 1}</div><div><div class="h">{h}</div>'
                    f'<div class="b">{b}</div></div></div>' for i, (h, b) in enumerate(TRAPS))
    st.markdown(f'<div class="traps">{cells}</div>', unsafe_allow_html=True)

    ui.section("Testing on the future, not the past", num="02")
    folds, sp = _fold_info()
    st.markdown(
        "If you shuffle hourly data before splitting it, the test set ends up full of hours whose neighbours "
        "the model already studied, and the score looks far better than it really is. So the last fifth of the "
        f"year ({pd.Timestamp(sp['test_start']).day} {pd.Timestamp(sp['test_start']):%B} onwards) was locked away until the very end.")
    st.markdown("Inside the training year, the model was tuned in five rounds. Each round learns from "
                "everything up to a date (grey) and is checked on the weeks right after it (green). The held-back "
                "test months are in amber. Press play to watch the window grow.")
    st.plotly_chart(charts.cv_folds_animation(folds), width="stretch", theme=None)
    ui.note("<b>The catch:</b> with only one year of data, the autumn test months have no earlier autumn to learn "
            "from. Temperature and sunshine carry some of the season, but not all of it.")

    ui.section("Keeping the test data clean", num="03")
    st.markdown(
        "Anything the model learns from data, such as the average used to scale temperature or the list of hours "
        "to encode, lives inside one scikit-learn pipeline. During tuning, that pipeline is rebuilt from scratch "
        "on each round's training part, so the checking weeks never influence it. The app loads the same saved "
        "pipeline and gives it your raw inputs, so there is no second copy of the preprocessing to drift out of "
        "step.")
    with st.expander("The pipeline in code"):
        st.code("""TransformedTargetRegressor(func=log1p, inverse_func=expm1,
  regressor=Pipeline([
    ("features", FunctionTransformer(add_time_features)),  # month sin/cos, day_of_week, is_weekend
    ("prep", ColumnTransformer([
        ("num", [SimpleImputer(median), StandardScaler()],  weather + month_sin/cos + is_weekend),
        ("cat", [SimpleImputer(most_frequent), OneHotEncoder(handle_unknown="ignore")],
                                                           hour, day_of_week, holiday)])),
    ("model", HistGradientBoostingRegressor(...))]))""", language="python")
        st.markdown(
            "- **Imputers.** The data has no missing values, so they change nothing during training. They are "
            "there so a gap in the app's input is filled instead of crashing.\n"
            "- **Hour as categories.** Weekdays have two rush hours. A single smooth sine wave can only describe "
            "one peak, so each hour gets its own column.\n"
            "- **Month as a circle.** October and November never appear in training. As categories they would "
            "become blank rows; on a circle, November sits next to December, which the model has seen.")

    ui.section("Why predict on a log scale", num="04")
    st.markdown(
        "Most hours are fairly quiet and a few are very busy, and the size of the errors grows with demand. "
        "Being 200 bikes off at 3,000 is fine; at 100 it isn't. So the model learns the logarithm of the count and "
        "converts back afterwards. Every error on this site is in real bikes per hour.")
    with st.expander("Why average error (MAE) picks the model"):
        st.markdown("It reads directly as \"off by this many bikes an hour, on average\", which is easy to judge. "
                    "Root mean squared error is shown too; it punishes the occasional big miss at rush hour more.")
