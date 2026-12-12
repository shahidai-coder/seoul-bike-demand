import pandas as pd
import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import (FMT, STEP, apply_preset, current_inputs, month_warning,
                              slider_bounds)

# Bands are the quartiles of all training hours (see the caption under the bar).
LEVEL_TEXT = {"Low": "a quiet hour", "Moderate": "an ordinary hour",
              "High": "a busy hour", "Very High": "a very busy hour, in the busiest quarter of the year"}


PRESET_ICON = {"Sunny summer evening": "🌇", "Rainy morning commute": "🌧️", "Snowy winter morning": "❄️",
               "Warm September afternoon": "☀️"}


def _slider(f: str, stats: dict):
    name, unit = utils.LABELS[f]
    lo, hi = slider_bounds(f, stats)
    st.slider(f"{ui.FIELD_ICON.get(f, '')} {name} ({unit})", lo, hi, step=STEP[f], key=f"in_{f}", format=FMT[f])


def render():
    meta, model = utils.get_meta(), utils.get_model()
    stats, thr = meta["feature_stats_train"], meta["demand_level_thresholds"]

    ui.page_head("Forecast", "Forecast an hour",
                 "Set the day and the weather, or load an example. The forecast updates as you move anything.")

    # Phones stack the columns, so the result would sit below every slider.
    # This compact line (shown only on narrow screens) keeps it in view.
    early = current_inputs()
    ep = int(utils.predict(model, early)[0])
    ui.html_block(f'<div class="mobile-pred">🚲 <b>{ep:,}</b><span>bikes at {early["hour"]:02d}:00</span></div>')

    st.markdown("**Quick start: load an example hour**")
    pc = st.columns(4)
    for i, name in enumerate(utils.PRESETS):
        pc[i].button(f"{PRESET_ICON.get(name, '')} {name}", on_click=apply_preset, args=(name,), width="stretch")

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        with st.container(border=True, key="card_pred_when"):
            ui.box_title("When", "The day and the hour you want to forecast.", i="📅")
            a, b = st.columns([1.2, 1], vertical_alignment="bottom")
            a.date_input("Date", key="in_date", format="DD/MM/YYYY")
            b.toggle("🎉 Public holiday", key="in_holiday")
            st.slider("🕒 Hour", 0, 23, key="in_hour", format="%d:00")
        with st.container(border=True, key="card_pred_weather"):
            ui.box_title("Weather", "What the forecast says for that hour.", i="🌦️")
            a, b = st.columns(2, gap="medium")
            with a:
                for f in ["temperature", "wind_speed", "rainfall"]:
                    _slider(f, stats)
            with b:
                for f in ["humidity", "solar_radiation", "snowfall"]:
                    _slider(f, stats)
            with st.expander("More weather: visibility and dew point"):
                _slider("visibility", stats)
                st.toggle("Work out dew point for me", key="in_auto_dew",
                          help="Dew point follows almost entirely from temperature and humidity, so by default "
                               "it is calculated from them. Turn this off to set it by hand.")
                if not st.session_state["in_auto_dew"]:
                    _slider("dew_point_temperature", stats)

    inp = current_inputs()
    pred = int(utils.predict(model, inp)[0])
    typical = utils.typical_for(meta, inp["date"], inp["hour"])
    level, css = utils.demand_level(pred, thr)
    day = pd.Timestamp(inp["date"])
    kind = "weekend" if day.dayofweek >= 5 else "weekday"
    preds = utils.predict_day(model, inp)

    with right:
        ui.html_block('<span class="sticky-col"></span>')
        ui.forecast_card(f"{day:%A} {day.day} {day:%B %Y}, {inp['hour']:02d}:00", pred,
                         LEVEL_TEXT[level][:1].upper() + LEVEL_TEXT[level][1:], css, typical, kind,
                         int(preds.sum()), int(preds.argmax()), int(preds.argmin()))
        st.plotly_chart(charts.bullet(pred, typical, meta["target_max_train"], thr), width="stretch",
                        config=charts.NOBAR, theme=None)
        st.caption(f"Teal bar: this forecast. Amber tick: a usual {kind} at {inp['hour']:02d}:00. Shaded bands "
                   f"split all training hours into quarters: below {thr['q25']:.0f}, {thr['q25']:.0f} to "
                   f"{thr['q50']:.0f}, {thr['q50']:.0f} to {thr['q75']:.0f}, and above {thr['q75']:.0f}.")
        if st.session_state["in_auto_dew"]:
            st.caption(f"Dew point worked out as {inp['dew_point_temperature']:.1f} °C.")

        for msg in utils.out_of_range(inp, stats):
            ui.note(f"{msg}. The model has no data out there, so it just repeats its forecast for the "
                    "nearest value it has seen.")
        if mw := month_warning(meta, inp["date"]):
            ui.note(mw, i="🍂")

    ui.section("The whole day", "Your weather held fixed for all 24 hours. Use it to see the shape of the day, "
               "not exact numbers for each hour; real weather never stays the same.")
    st.plotly_chart(charts.day_curve(preds, inp["hour"], meta["typical_by_hour"][kind]),
                    width="stretch", config=charts.NOBAR, theme=None)
