import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import DATASET_URL, GITHUB_URL


def render():
    m = utils.get_metrics()
    naive = m["baselines_test"]["naive_hour_mean"]["mae"]

    ui.lead("How many bikes will Seoul rent this hour?",
            "This app forecasts hourly demand for Seoul's public bikes from the date, the time and the weather. "
            "It was trained on one year of real rentals and tested on three months it had never seen.",
            [("Try the forecaster", "/predictor"), ("Source code on GitHub", GITHUB_URL),
             ("The dataset", DATASET_URL)])

    ui.figures([
        (f"{m['test']['mae']:,.0f}", "bikes an hour: the forecast's average miss on unseen autumn data"),
        (f"{naive:,.0f}", "bikes an hour: the miss if you just guessed the usual amount for that hour"),
        (f"{m['improvement_vs_naive_pct']:.0f}%", "smaller error than that simple guess"),
        (f"{m['rows_modelled']:,}", "hours of real rentals, December 2017 to November 2018"),
    ])

    left, right = st.columns([1.45, 1], gap="large")
    with left:
        hm = utils.get_csv("train_hour_month.csv", index_col=0)
        st.plotly_chart(charts.heatmap(hm), width="stretch", config=charts.NOBAR, theme=None)
    with right:
        st.markdown("### What the year looks like")
        st.markdown(
            "On weekdays there are two rush hours, around 8 in the morning and 6 in the evening. "
            "The busiest hours of the whole year are warm summer evenings, and winter nights are almost empty.\n\n"
            "October and November are missing from this chart on purpose. They were kept aside to test the "
            "model, so it has never seen autumn, and it shows: it forecasts too low for those months.")

    st.markdown("## How a forecast is made")
    ui.pipeline_flow("gradient-boosted trees")
    st.caption("All six steps are one saved scikit-learn object. The app hands it your raw inputs and gets "
               "bikes per hour back.")
