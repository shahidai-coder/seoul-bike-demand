import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import DATASET_URL, DOI_URL, GITHUB_URL, MODEL_LABELS


def render():
    m = utils.get_metrics()
    ui.hero("🚲 Seoul Bike Demand Forecaster",
            "Predicts how many public bikes Seoul will rent in a given hour from the date, the hour "
            "and a weather forecast — a scikit-learn pipeline tuned with time-series cross-validation.",
            [("GitHub repo", GITHUB_URL), ("UCI dataset", DATASET_URL), ("DOI 10.24432/C5F62R", DOI_URL)])

    c = st.columns(4)
    with c[0]:
        ui.kpi_card("Test MAE", f'<span class="kpi-accent">{m["test"]["mae"]:,.0f}</span>',
                    "bikes/hour, held-out Sep–Nov 2018", 1)
    with c[1]:
        ui.kpi_card("Test R²", f'{m["test"]["r2"]:.2f}', "share of variance explained", 2)
    with c[2]:
        ui.kpi_card("vs naive baseline", f'<span class="kpi-accent">−{m["improvement_vs_naive_pct"]:.1f}%</span>',
                    f'MAE vs hour-of-day mean ({m["baselines_test"]["naive_hour_mean"]["mae"]:,.0f})', 3)
    with c[3]:
        ui.kpi_card("Rows modelled", f'{m["rows_modelled"]:,}', "hours where the system was running", 4)

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        hm = utils.get_csv("train_hour_month.csv", index_col=0)
        st.plotly_chart(charts.heatmap(hm), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("#### What the heatmap says")
        st.markdown(
            "- **Two daily peaks** — morning (~8:00) and evening (~18:00) commutes.\n"
            "- **Summer evenings** are the busiest hours of the year; winter nights the quietest.\n"
            "- Oct and Nov are missing: the last ~20% of the year is the **held-out test set**, "
            "so the model has never seen autumn demand.")
        ui.info("Every number on this site comes from code run on the real UCI data. "
                "Nothing is simulated.")

    st.markdown("#### How it works")
    ui.pipeline_flow(MODEL_LABELS.get(m["model_name"], m["model_name"]))
    st.caption("One scikit-learn object does all of this, so the app sends raw inputs and gets bikes/hour back.")
