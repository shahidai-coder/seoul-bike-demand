import pandas as pd
import streamlit as st

from app import charts, components as ui, utils
from app.views.shared import DATASET_URL, GITHUB_URL

# Short weather descriptions and colour accents for the example forecasts.
EXAMPLE_STYLE = {
    "Sunny summer evening": ("", "27 °C, dry, 18:00 on a Friday in June"),
    "Rainy morning commute": ("wet", "22 °C, 5 mm of rain, 8:00 on a Tuesday in July"),
    "Snowy winter morning": ("cold", "−3 °C, 2 cm of snow, 8:00 on a Tuesday in January"),
    "Warm September afternoon": ("warm", "24 °C, dry and sunny, 15:00 on a Thursday"),
}


def _examples(model):
    cells = []
    for name, preset in utils.PRESETS.items():
        css, cond = EXAMPLE_STYLE.get(name, ("", ""))
        n = int(utils.predict(model, preset)[0])
        cells.append(f'<div class="ex {css}"><div class="name">{name}</div><div class="cond">{cond}</div>'
                     f'<span class="n">{n:,}</span> <span class="u">bikes in that hour</span></div>')
    st.markdown(f'<div class="examples">{"".join(cells)}</div>', unsafe_allow_html=True)


def render():
    m, meta, model = utils.get_metrics(), utils.get_meta(), utils.get_model()
    f = utils.get_overview_facts()
    naive = m["baselines_test"]["naive_hour_mean"]["mae"]

    ui.lead("How many bikes will Seoul rent this hour?",
            "Seoul's public bikes, Ddareungi, are rented by the hundreds every hour, and the number swings from "
            "almost none on a frozen night to more than three thousand on a summer evening. This app learns those "
            "swings from a year of real rentals and forecasts any hour from the date, the time and the weather.",
            [("Try the forecaster", "/predictor"), ("How well it works", "/report"),
             ("Source code", GITHUB_URL), ("The dataset", DATASET_URL)])

    ui.figures([
        (f"{m['test']['mae']:,.0f}", "bikes an hour: the forecast's average miss on three unseen autumn months"),
        (f"{naive:,.0f}", "bikes an hour: the miss if you just guessed the usual amount for that hour"),
        (f"{m['improvement_vs_naive_pct']:.0f}%", "smaller error than that simple guess"),
        (f"{m['rows_modelled']:,}", "hours of real rentals, December 2017 to November 2018"),
    ])

    # ---------------------------------------------------------------- the daily rhythm
    st.markdown("## The rhythm of a day")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        st.plotly_chart(charts.day_rhythm(meta["typical_by_hour"]), width="stretch",
                        config=charts.NOBAR, theme=None)
    with right:
        wd, we = meta["typical_by_hour"]["weekday"], meta["typical_by_hour"]["weekend"]
        st.markdown(
            f"On a weekday, rentals jump to about **{wd[8]:,.0f}** at 8:00 as people ride to work, dip through "
            f"the day, then climb even higher to about **{wd[18]:,.0f}** at 18:00 on the way home.\n\n"
            f"Weekends have no morning rush. Demand builds slowly and peaks in the late afternoon at about "
            f"**{max(we):,.0f}**.\n\n"
            "That's why the hour of the day is the single most important thing the model looks at.")

    # ---------------------------------------------------------------- weather and calendar
    st.markdown("## What the weather does")
    cells = [
        ("down", f"−{f['rain_drop_pct']:.0f}%", "when it rains",
         f"Even light rain changes everything: {f['wet']:,.0f} bikes an hour on average, against "
         f"{f['dry']:,.0f} when it's dry. It rained in only {f['rain_share_pct']:.0f}% of hours."),
        ("down", f"−{f['snow_drop_pct']:.0f}%", "when there's snow on the ground",
         f"Hours with snow average just {f['snow']:,.0f} bikes, partly because they are also the coldest hours."),
        ("flat", f"−{f['holiday_drop_pct']:.0f}%", "on public holidays",
         f"No commute, no rush hours: {f['holiday']:,.0f} bikes an hour on holidays against "
         f"{f['workday']:,.0f} on other days."),
    ]
    st.markdown('<div class="facts">' + "".join(
        f'<div class="fact"><div class="big {c}">{n}</div><div class="h">{h}</div><div class="b">{b}</div></div>'
        for c, n, h, b in cells) + "</div>", unsafe_allow_html=True)

    left, right = st.columns([1.6, 1], gap="large")
    with left:
        st.plotly_chart(charts.temperature_effect(f["temp_bins"]), width="stretch",
                        config=charts.NOBAR, theme=None)
    with right:
        b = f["temp_bins"]
        cold, best = b.iloc[0], b.loc[b["mean"].idxmax()]
        hot = b.iloc[-1]
        st.markdown(
            f"Temperature is the strongest weather signal. Around {cold['mid']:.0f} °C only about "
            f"{cold['mean']:,.0f} bikes go out each hour; around {best['mid']:.0f} °C it's {best['mean']:,.0f}.\n\n"
            f"Past that, heat starts to put people off: at about {hot['mid']:.0f} °C the average falls back to "
            f"{hot['mean']:,.0f}. A straight line can't capture that rise-then-fall, which is one reason tree "
            "models beat the linear one here.")

    r = f["record"]
    when = pd.Timestamp(r["date"])
    st.markdown(f'<div class="record"><span class="n">{r["count"]:,}</span><span class="t">bikes rented in a '
                f'single hour, the busiest of the training year: {when:%A} {when.day} {when:%B %Y} at '
                f'{r["hour"]:02d}:00, {r["temp"]:.0f} °C and dry. Across the training period, '
                f'{f["total_rentals"]:,} rentals in all.</span></div>', unsafe_allow_html=True)

    # ---------------------------------------------------------------- the year
    st.markdown("## The whole year at a glance")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        hm = utils.get_csv("train_hour_month.csv", index_col=0)
        st.plotly_chart(charts.heatmap(hm), width="stretch", config=charts.NOBAR, theme=None)
    with right:
        st.markdown(
            "Each square is one hour of the day in one month; brighter means busier. You can see both rush "
            "hours as horizontal bands, the long dark winter, and June evenings glowing at the top of the year.\n\n"
            "October and November are missing on purpose. They were held back to test the model, so it has "
            "never seen autumn, and it shows: it forecasts too low for those months. The "
            "[results page](/report) has the details.")

    # ---------------------------------------------------------------- live examples
    st.markdown("## Four hours, forecast live")
    st.markdown("These numbers come straight from the model each time the page loads. Open the "
                "[forecaster](/predictor) to change any of them.")
    _examples(model)

    # ---------------------------------------------------------------- pipeline
    st.markdown("## How a forecast is made")
    ui.pipeline_flow("gradient-boosted trees")
    st.caption("All six steps are one saved scikit-learn object. The app hands it your raw inputs and gets "
               "bikes per hour back.")
