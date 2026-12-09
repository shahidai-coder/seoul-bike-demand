import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import FEATURE_LABELS, MODEL_LABELS


def render():
    meta, m = utils.get_meta(), utils.get_metrics()
    comp = utils.get_csv("model_comparison.csv")
    comp["label"] = comp.model.map(MODEL_LABELS)
    tp = utils.get_csv("test_predictions.csv", parse_dates=["datetime"])
    sp = m["split"]

    st.markdown("## 📊 Model Report")
    st.caption(f"Train: {sp['train_start']} → {sp['train_end']} ({sp['n_train']:,} h) · "
               f"Test: {sp['test_start']} → {sp['test_end']} ({sp['n_test']:,} h)")

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            ui.panel_title("Cross-validation", "TRAIN ONLY · used to choose the model", "cv")
            c = st.columns(2)
            c[0].metric("CV MAE", f"{m['cv']['mae']:,.1f}")
            c[1].metric("CV RMSE", f"{m['cv']['rmse']:,.1f}")
            st.caption(f"± {m['cv']['mae_std']:,.1f} std across the 5 folds — mostly seasonal: early folds "
                       "validate on quiet winter weeks, later folds on busy, never-seen warm weeks.")
            st.plotly_chart(charts.model_bars(comp), width="stretch", config={"displayModeBar": False})
    with right:
        with st.container(border=True):
            ui.panel_title("Held-out test", "TOUCHED ONCE · final score", "test")
            c = st.columns(3)
            c[0].metric("Test MAE", f"{m['test']['mae']:,.1f}")
            c[1].metric("Test RMSE", f"{m['test']['rmse']:,.1f}")
            c[2].metric("Test R²", f"{m['test']['r2']:.3f}")
            st.plotly_chart(charts.scatter_pred(tp), width="stretch", config={"displayModeBar": False})

    table = comp[["label", "kind", "cv_mae_mean", "cv_mae_std", "cv_rmse_mean", "train_mae_mean",
                  "overfit_gap", "mean_fit_time_s", "test_mae", "test_rmse", "test_r2"]].rename(columns={
        "label": "Model", "kind": "Type", "cv_mae_mean": "CV MAE", "cv_mae_std": "CV MAE std",
        "cv_rmse_mean": "CV RMSE", "train_mae_mean": "Train MAE", "overfit_gap": "CV − train gap",
        "mean_fit_time_s": "Fit time (s)", "test_mae": "Test MAE", "test_rmse": "Test RMSE", "test_r2": "Test R²"})
    num = table.select_dtypes("number").columns
    table[num] = table[num].round(1)
    table["Test R²"] = comp["test_r2"].round(3)
    table["Fit time (s)"] = comp["mean_fit_time_s"].round(2)
    st.dataframe(table, width="stretch", hide_index=True)
    st.caption("The model was chosen by lowest CV MAE before the test set was used. Random Forest and "
               "HistGradientBoosting are tied within noise on CV (0.3 bikes apart, std ≈ 115); HGB is also "
               "smaller and faster. Test scores for non-selected models are shown for context only.")

    st.markdown("#### Best hyperparameters")
    ui.chips(meta["best_params"])

    st.markdown("### Test period in detail")
    st.plotly_chart(charts.test_series(tp), width="stretch")

    by_m = tp.groupby(tp.datetime.dt.month).residual.mean()
    worst = {k: v for k, v in by_m.items() if k in (10, 11)}
    if worst:
        ui.warn("Known weakness: the model <b>under-predicts October and November</b> "
                + ", ".join(f"({'Oct' if k == 10 else 'Nov'}: {v:+,.0f} bikes/hour mean residual)"
                            for k, v in worst.items())
                + ". Neither month exists in the training year, and autumn riders are more numerous at a "
                  "given temperature than winter riders. With one year of data this cannot be fixed "
                  "without using the test set — so it is reported, not hidden.")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.plotly_chart(charts.residuals_by_hour(utils.get_csv("residuals_by_hour.csv")),
                        width="stretch", config={"displayModeBar": False})
    with c2:
        st.plotly_chart(charts.mae_by_month(utils.get_csv("mae_by_month.csv")),
                        width="stretch", config={"displayModeBar": False})

    imp = utils.get_csv("importance.csv")
    imp["label"] = imp.feature.map(FEATURE_LABELS)
    st.plotly_chart(charts.importance(imp), width="stretch", config={"displayModeBar": False})
    st.caption("Each raw input is shuffled 10 times on the test set; the bar is how much MAE gets worse. "
               "Shuffling “Date” scrambles month, weekday and weekend together. Correlated inputs (temperature, "
               "dew point, humidity) share credit, so each one alone looks less important than the group.")
