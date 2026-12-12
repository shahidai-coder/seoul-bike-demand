import pandas as pd
import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import FEATURE_LABELS, MODEL_LABELS


def render():
    meta, m = utils.get_meta(), utils.get_metrics()
    comp = utils.get_csv("model_comparison.csv")
    comp["label"] = comp.model.map(MODEL_LABELS)
    tp = utils.get_csv("test_predictions.csv", parse_dates=["datetime"])
    sp = m["split"]
    fmt = lambda d: f"{pd.Timestamp(d).day} {pd.Timestamp(d):%b %Y}"  # %-d is not portable to Windows

    ui.page_head("Results", "How well it works",
                 f"The model learned from <b>{fmt(sp['train_start'])} to {fmt(sp['train_end'])}</b> "
                 f"({sp['n_train']:,} hours). It was then tested once on <b>{fmt(sp['test_start'])} to "
                 f"{fmt(sp['test_end'])}</b> ({sp['n_test']:,} hours), data it had never seen.")

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True, key="card_report_cv"):
            ui.box_title("Choosing the model", i="🧪", sub=
                           "Cross-validation inside the training year only. This is what picked the winner.")
            c = st.columns(2)
            c[0].metric("Average error", f"{m['cv']['mae']:,.0f}")
            c[1].metric("RMSE", f"{m['cv']['rmse']:,.0f}")
            st.plotly_chart(charts.model_bars(comp), width="stretch", config=charts.NOBAR, theme=None)
            st.caption(f"The ±{m['cv']['mae_std']:,.0f} spread is mostly the seasons: early rounds are checked "
                       "on quiet winter weeks, later rounds on busy warm weeks the model hadn't seen yet.")
    with right:
        with st.container(border=True, key="card_report_test"):
            ui.box_title("Final test", "Run once, after the model was chosen. These are the honest numbers.", i="🏁")
            c = st.columns(3)
            c[0].metric("Average error", f"{m['test']['mae']:,.0f}")
            c[1].metric("RMSE", f"{m['test']['rmse']:,.0f}")
            c[2].metric("R²", f"{m['test']['r2']:.2f}")
            st.plotly_chart(charts.scatter_pred(tp), width="stretch", config=charts.NOBAR, theme=None)

    ui.section("Every model side by side", "Three tuned models and two simple baselines. Errors are in bikes per hour.")
    table = comp[["label", "kind", "cv_mae_mean", "cv_mae_std", "train_mae_mean", "mean_fit_time_s",
                  "test_mae", "test_rmse", "test_r2"]].rename(columns={
        "label": "Model", "kind": "Type", "cv_mae_mean": "CV error", "cv_mae_std": "CV spread (std)",
        "train_mae_mean": "Error on its own training data", "mean_fit_time_s": "Seconds to train",
        "test_mae": "Test error", "test_rmse": "Test RMSE", "test_r2": "Test R²"})
    table["Type"] = table["Type"].map({"tuned": "tuned model", "baseline": "simple baseline"})
    num = table.select_dtypes("number").columns
    table[num] = table[num].round(0)
    table["Test R²"] = comp["test_r2"].round(2)
    table["Seconds to train"] = comp["mean_fit_time_s"].round(2)
    st.dataframe(table, width="stretch", hide_index=True)
    st.markdown("Errors are in bikes per hour. HistGradientBoosting and Random Forest are effectively tied in "
                "cross-validation: 0.3 bikes apart, with a spread of about 115. I kept HistGradientBoosting "
                "because it is smaller and about nine times faster to train. Test scores for the other models are "
                "shown for comparison only; they played no part in the choice.")
    st.markdown("**Settings the search chose**")
    ui.chips(meta["best_params"])

    ui.section("The test period, hour by hour", "Forecast against what really happened. Use the buttons or the slider to zoom.")
    st.plotly_chart(charts.test_series(tp), width="stretch", theme=None)

    by_m = tp.groupby(tp.datetime.dt.month).residual.mean()
    parts = [f"{pd.Timestamp(2018, k, 1):%B} by {v:,.0f} bikes an hour" for k, v in by_m.items() if k in (10, 11)]
    if parts:
        ui.note("<b>The main weakness:</b> the model forecasts too low in " + " and ".join(parts) + " on average. "
                "Neither month is in the training year, and in autumn more people ride at a given temperature "
                "than in the winter months the model learned from. Fixing this properly needs more years of "
                "data; tuning it against the test set would just hide it.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.plotly_chart(charts.residuals_by_hour(utils.get_csv("residuals_by_hour.csv")),
                        width="stretch", config=charts.NOBAR, theme=None)
    with c2:
        st.plotly_chart(charts.mae_by_month(utils.get_csv("mae_by_month.csv")),
                        width="stretch", config=charts.NOBAR, theme=None)

    ui.section("What the model relies on", "Permutation importance: how much worse the forecast gets when one input is scrambled.")
    imp = utils.get_csv("importance.csv")
    imp["label"] = imp.feature.map(FEATURE_LABELS)
    st.plotly_chart(charts.importance(imp), width="stretch", config=charts.NOBAR, theme=None)
    st.markdown("Each input was scrambled ten times on the test data to see how much worse the forecast got. "
                "The hour matters far more than anything else; temperature comes second. Temperature, dew point "
                "and humidity carry overlapping information, so each one looks less important alone than the "
                "three do together.")
