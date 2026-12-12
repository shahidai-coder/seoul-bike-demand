import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import current_inputs, month_warning

SWEEPABLE = ["temperature", "hour", "humidity", "rainfall", "solar_radiation", "wind_speed",
             "visibility", "snowfall", "dew_point_temperature"]


def _scenario(tag: str, stats: dict):
    with st.container(border=True, key=f"card_whatif_{tag}"):
        ui.box_title(f"Day {tag}", i="🅰️" if tag == "A" else "🅱️")
        a, b = st.columns(2)
        a.date_input("📅 Date", key=f"{tag}_date", format="DD/MM/YYYY")
        b.toggle("🎉 Public holiday", key=f"{tag}_holiday")
        st.slider("🕒 Hour", 0, 23, key=f"{tag}_hour", format="%d:00")
        st.slider("🌡️ Temperature (°C)", -20.0, 40.0, step=0.5, key=f"{tag}_temperature", format="%.1f")
        st.slider("💧 Humidity (%)", 0, 100, key=f"{tag}_humidity")
        st.slider("🌧️ Rainfall (mm)", 0.0, 35.0, step=0.5, key=f"{tag}_rainfall", format="%.1f")
        st.slider("☀️ Sunshine, as solar radiation (MJ/m²)", 0.0, 3.5, step=0.05, key=f"{tag}_solar_radiation",
                  format="%.2f")
    ss = st.session_state
    inp = {k: ss[f"{tag}_{k}"] for k in
           ["date", "hour", "temperature", "humidity", "rainfall", "solar_radiation", "holiday"]}
    # Inputs not shown are fixed at their training medians; dew point is worked out.
    for k in ["wind_speed", "visibility", "snowfall"]:
        inp[k] = stats[k]["median"]
    inp["dew_point_temperature"] = None
    return inp


def render():
    meta, model = utils.get_meta(), utils.get_model()
    stats = meta["feature_stats_train"]

    ui.page_head("What if", "What if…?", "Change one thing and see how the forecast responds.")

    ui.section("One input at a time", "Everything else stays as you set it on the Forecast page. The input moves "
               "across the full range seen in the training data, and the model is asked again at every step.", "01")
    base = current_inputs()
    feat = st.segmented_control("Which input should change?", SWEEPABLE, default="temperature", key="sweep_feat",
                                format_func=lambda f: f"{ui.FIELD_ICON.get(f, '')} {utils.LABELS[f][0]}")
    feat = feat or "temperature"
    grid, preds = utils.sweep(model, base, feat, stats)
    cur = base.get(feat)
    if cur is None:
        cur = utils.dew_point(base["temperature"], base["humidity"])
    name, unit = utils.LABELS[feat]
    st.plotly_chart(charts.sweep_curve(grid, preds, name, unit, cur), width="stretch", config=charts.NOBAR, theme=None)
    lo_i, hi_i = int(preds.argmin()), int(preds.argmax())
    ui.kpis([
        ("📉", f"{preds.min():,}", f"lowest forecast, at {name.lower()} {grid[lo_i]:.1f} {unit}"),
        ("📈", f"{preds.max():,}", f"highest forecast, at {name.lower()} {grid[hi_i]:.1f} {unit}"),
        ("↔️", f"{preds.max() - preds.min():,}", "bikes an hour between the two"),
        ("🎚️", f"{cur:.1f}", f"your current setting ({unit})"),
    ])
    st.caption(f"The forecast ranges from **{preds.min():,}** bikes an hour ({name.lower()} {grid[lo_i]:.1f} {unit}) "
                f"to **{preds.max():,}** ({grid[hi_i]:.1f} {unit}). The line moves in steps because the model is "
                "built from decision trees; a flat stretch means the training data showed no difference there.")
    if mw := month_warning(meta, base["date"]):
        ui.note(mw)

    ui.section("Compare two days", "Wind, visibility and snow are held at typical values, and dew point is "
               "worked out for you.", "02")
    ca, cb = st.columns(2, gap="large")
    with ca:
        a = _scenario("A", stats)
    with cb:
        b = _scenario("B", stats)
    pa, pb = int(utils.predict(model, a)[0]), int(utils.predict(model, b)[0])
    k = st.columns(3)
    k[0].metric("Day A", f"{pa:,} bikes")
    k[1].metric("Day B", f"{pb:,} bikes")
    k[2].metric("Difference", f"{pb - pa:+,}", f"{(pb - pa) / max(pa, 1):+.0%} compared with A", delta_color="off")
    st.plotly_chart(charts.ab_curves(utils.predict_day(model, a), utils.predict_day(model, b)),
                    width="stretch", config=charts.NOBAR, theme=None)
