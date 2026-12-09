import pandas as pd
import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import (FMT, INPUT_FIELDS, STEP, apply_preset, current_inputs, month_warning,
                              slider_bounds)


def render():
    meta, model = utils.get_meta(), utils.get_model()
    stats, thr = meta["feature_stats_train"], meta["demand_level_thresholds"]

    st.markdown("## 🔮 Live Predictor")
    st.caption("Change anything — the prediction recomputes instantly. Sliders allow a little beyond the "
               "training range so you can see the extrapolation warning.")

    # Phone layout: columns stack, so the result would sit below every slider.
    # This compact bar (visible only on narrow screens via CSS) keeps it in view.
    early = current_inputs()
    ep = int(utils.predict(model, early)[0])
    elevel, ecss = utils.demand_level(ep, thr)
    st.markdown(f'<div class="mobile-pred"><span class="pred-number" style="font-size:2rem">{ep:,}</span>'
                f'<span class="pred-unit">bikes/h · {early["hour"]:02d}:00</span> '
                f'<span class="level {ecss}">{elevel}</span></div>', unsafe_allow_html=True)

    pc = st.columns(4)
    for i, name in enumerate(utils.PRESETS):
        pc[i].button(name, on_click=apply_preset, args=(name,), width="stretch")

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        with st.container(border=True):
            a, b = st.columns(2)
            a.date_input("Date", key="in_date")
            b.toggle("Public holiday", key="in_holiday")
            st.slider("Hour of day", 0, 23, key="in_hour", format="%d:00")
            for f in INPUT_FIELDS:
                name, unit = utils.LABELS[f]
                lo, hi = slider_bounds(f, stats)
                if f == "dew_point_temperature":
                    st.toggle("Derive dew point from temperature & humidity", key="in_auto_dew",
                              help="Dew point is almost a function of temperature and humidity (r = 0.91 "
                                   "with temperature). Deriving it keeps inputs physically consistent.")
                    if st.session_state["in_auto_dew"]:
                        continue
                st.slider(f"{name} ({unit})", lo, hi, step=STEP[f], key=f"in_{f}", format=FMT[f])

    inp = current_inputs()
    pred = int(utils.predict(model, inp)[0])
    typical = utils.typical_for(meta, inp["date"], inp["hour"])
    level, css = utils.demand_level(pred, thr)
    day = pd.Timestamp(inp["date"])

    with right:
        with st.container(border=True):
            st.markdown(
                f'<div class="kpi-label">{day:%A %d %b %Y} · {inp["hour"]:02d}:00</div>'
                f'<div style="margin:.35rem 0 .5rem"><span class="pred-number">{pred:,}</span>'
                f'<span class="pred-unit">bikes / hour</span></div>'
                f'<span class="level {css}">{level} demand</span>', unsafe_allow_html=True)
            st.plotly_chart(charts.gauge(pred, typical, meta["target_max_train"], thr),
                            width="stretch", config={"displayModeBar": False})
            st.caption(f"Amber line = typical {'weekend' if day.dayofweek >= 5 else 'weekday'} demand at "
                       f"{inp['hour']:02d}:00 in training data ({typical:,.0f}). Levels use training-data "
                       f"quartiles: Low < {thr['q25']:.0f} ≤ Moderate < {thr['q50']:.0f} ≤ High < "
                       f"{thr['q75']:.0f} ≤ Very High.")
            if st.session_state["in_auto_dew"]:
                st.caption(f"Dew point (derived): {inp['dew_point_temperature']:.1f} °C")

        for msg in utils.out_of_range(inp, stats):
            ui.warn(f"{msg}. The model is extrapolating — trees predict flat beyond the data they saw.")
        mw = month_warning(meta, inp["date"])
        if mw:
            ui.warn(mw)

    st.markdown("### 📈 Predict my whole day")
    preds = utils.predict_day(model, inp)
    key = "weekend" if day.dayofweek >= 5 else "weekday"
    st.plotly_chart(charts.day_curve(preds, inp["hour"], meta["typical_by_hour"][key]),
                    width="stretch", config={"displayModeBar": False})
    c = st.columns(3)
    c[0].metric("Total for the day", f"{preds.sum():,} rentals")
    c[1].metric("Peak hour", f"{int(preds.argmax()):02d}:00", f"{preds.max():,} bikes", delta_color="off")
    c[2].metric("Quietest hour", f"{int(preds.argmin()):02d}:00", f"{preds.min():,} bikes", delta_color="off")
    st.caption("The weather is held constant across all 24 hours — a simplification; real weather changes "
               "through the day (e.g. solar radiation is 0 at night).")
