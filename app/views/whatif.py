import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import current_inputs, month_warning


def _scenario(tag: str, stats: dict):
    with st.container(border=True):
        st.markdown(f"#### Scenario {tag}")
        a, b = st.columns(2)
        a.date_input("Date", key=f"{tag}_date")
        b.toggle("Holiday", key=f"{tag}_holiday")
        st.slider("Hour", 0, 23, key=f"{tag}_hour", format="%d:00")
        st.slider("Temperature (°C)", -20.0, 40.0, step=0.5, key=f"{tag}_temperature")
        st.slider("Humidity (%)", 0, 100, key=f"{tag}_humidity")
        st.slider("Rainfall (mm)", 0.0, 35.0, step=0.5, key=f"{tag}_rainfall")
        st.slider("Solar radiation (MJ/m²)", 0.0, 3.5, step=0.05, key=f"{tag}_solar_radiation")
    ss = st.session_state
    inp = {k: ss[f"{tag}_{k}"] for k in
           ["date", "hour", "temperature", "humidity", "rainfall", "solar_radiation", "holiday"]}
    # Inputs not shown are fixed at TRAINING medians; dew point is derived.
    for k in ["wind_speed", "visibility", "snowfall"]:
        inp[k] = stats[k]["median"]
    inp["dew_point_temperature"] = None
    return inp


def render():
    meta, model = utils.get_meta(), utils.get_model()
    stats = meta["feature_stats_train"]
    st.markdown("## 🧪 What-If Lab")

    st.markdown("### Sweep one input")
    st.caption("Starts from the inputs currently set on the Live Predictor page, varies one input across its "
               "full training range, and asks the model at every point (a live partial-dependence-style curve).")
    base = current_inputs()
    options = ["temperature", "hour", "humidity", "rainfall", "solar_radiation", "wind_speed",
               "visibility", "snowfall", "dew_point_temperature"]
    feat = st.selectbox("Input to sweep", options, format_func=lambda f: utils.LABELS[f][0])
    grid, preds = utils.sweep(model, base, feat, stats)
    cur = base.get(feat)
    if cur is None:
        cur = utils.dew_point(base["temperature"], base["humidity"])
    name, unit = utils.LABELS[feat]
    st.plotly_chart(charts.sweep_curve(grid, preds, name, unit, cur), width="stretch",
                    config={"displayModeBar": False})
    lo_i, hi_i = int(preds.argmin()), int(preds.argmax())
    st.caption(f"Range of predictions: {preds.min():,} bikes/hour at {grid[lo_i]:.1f} {unit} → "
               f"{preds.max():,} at {grid[hi_i]:.1f} {unit}. Tree models give step-shaped curves; flat "
               "stretches mean the model found no signal there in training. "
               + ("Temperature/humidity sweeps re-derive dew point so inputs stay physical."
                  if feat in ("temperature", "humidity") else ""))
    if mw := month_warning(meta, base["date"]):
        ui.warn(mw)

    st.markdown("### Scenario A vs B")
    st.caption("Wind speed, visibility and snowfall are fixed at training medians; dew point is derived.")
    ca, cb = st.columns(2, gap="large")
    with ca:
        a = _scenario("A", stats)
    with cb:
        b = _scenario("B", stats)
    pa, pb = int(utils.predict(model, a)[0]), int(utils.predict(model, b)[0])
    k = st.columns(3)
    k[0].metric("Scenario A", f"{pa:,} bikes/h")
    k[1].metric("Scenario B", f"{pb:,} bikes/h")
    k[2].metric("B − A", f"{pb - pa:+,}", f"{(pb - pa) / max(pa, 1):+.0%}")
    st.plotly_chart(charts.ab_curves(utils.predict_day(model, a), utils.predict_day(model, b)),
                    width="stretch", config={"displayModeBar": False})
