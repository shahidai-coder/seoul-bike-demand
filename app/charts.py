"""All Plotly figures share one template so every chart matches the app.

Colours follow the light/dark switch: each chart reads the palette for the
current session when it is drawn (see `C` and `themed`).
"""
from __future__ import annotations

import functools

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

FONT = "Public Sans, system-ui, sans-serif"

# One accent per chart (the Ddareungi green). Everything else sits in neutral steps of the ink ramp.
# AMBER only marks the held-out test months, the one place a second hue carries meaning.
PALETTES = {
    "light": dict(
        INK="#17181B", INK_SOFT="#4D5159", MUTED="#6B6F78", RULE="#D6D8DC",
        GREEN="#15803D", GREEN_FILL="rgba(21,128,61,.08)", NEUTRAL="#9A9EA6", NEUTRAL_SOFT="#C9CCD1",
        AMBER="#B7791F", SURFACE="#FFFFFF", GRID="#EEEFF1", ACTUAL="#B4B7BD", OFF="#EEEFF1", OFF_TEST="#F5ECDA",
        SLIDER_BG="#F1F2F4", ACTIVE="#E9F6EE", TICK="#17181B",
        HEAT=[[0, "#F4F5F6"], [0.3, "#CDEBD8"], [0.65, "#4FAE78"], [1, "#0B4D25"]],
        BANDS=["#F4F5F6", "#ECEDEF", "#E3E5E8", "#DADCE0"]),
    "dark": dict(
        INK="#ECEDEF", INK_SOFT="#A6A9B0", MUTED="#868A92", RULE="#33363B",
        GREEN="#3FBF7F", GREEN_FILL="rgba(63,191,127,.10)", NEUTRAL="#6B6F77", NEUTRAL_SOFT="#3A3D42",
        AMBER="#D9A648", SURFACE="#17181B", GRID="#222428", ACTUAL="#5B5F66", OFF="#222428", OFF_TEST="#3A3222",
        SLIDER_BG="#1F2124", ACTIVE="#1E3A2B", TICK="#ECEDEF",
        HEAT=[[0, "#17181B"], [0.3, "#1D3A2B"], [0.65, "#2F8F5C"], [1, "#B9EBCF"]],
        BANDS=["#1C1D20", "#212326", "#26282C", "#2C2E32"]),
}
MONO = "IBM Plex Mono, ui-monospace, monospace"


def mode() -> str:
    return st.session_state.get("ui_theme", "dark")


class _Palette:
    """`C.GREEN` etc. resolve to the current session's theme at draw time."""
    def __getattr__(self, name):
        return PALETTES[mode()][name]


C = _Palette()


def _template(m: str) -> go.layout.Template:
    P = PALETTES[m]
    return go.layout.Template(layout=dict(
        font=dict(family=FONT, color=P["INK_SOFT"], size=13),
        title=dict(font=dict(family=FONT, size=15, color=P["INK"], weight=500), x=0, xanchor="left",
                   xref="container", pad=dict(l=20, t=8)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[P["GREEN"], P["NEUTRAL"], P["AMBER"], P["MUTED"]],
        xaxis=dict(gridcolor=P["GRID"], zerolinecolor=P["RULE"], linecolor=P["RULE"], tickcolor=P["RULE"], showline=False,
                   automargin=True, tickfont=dict(family=MONO, size=11, color=P["MUTED"]),
                   title=dict(standoff=12, font=dict(size=12, color=P["MUTED"]))),
        yaxis=dict(gridcolor=P["GRID"], zerolinecolor=P["RULE"], linecolor=P["RULE"], tickcolor=P["RULE"], showline=False,
                   automargin=True, tickfont=dict(family=MONO, size=11, color=P["MUTED"]),
                   title=dict(standoff=12, font=dict(size=12, color=P["MUTED"]))),
        hoverlabel=dict(bgcolor=P["SURFACE"], bordercolor=P["RULE"], font=dict(color=P["INK"], family=FONT)),
        margin=dict(l=20, r=20, t=48, b=12),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
        transition=dict(duration=300, easing="cubic-out"),
    ))


TEMPLATES = {m: _template(m) for m in PALETTES}
pio.templates["seoul"] = TEMPLATES["light"]


def themed(fn):
    """Apply the current theme's template to a chart function's figure."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        fig = fn(*a, **kw)
        fig.update_layout(template=TEMPLATES[mode()])
        return fig
    return wrapper


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NOBAR = {"displayModeBar": False}


@themed
def heatmap(hm: pd.DataFrame) -> go.Figure:
    # Chronological order of the training year: Dec 2017 first, then Jan..Sep 2018.
    cols = sorted((int(c) for c in hm.columns), key=lambda m: (m < 12, m))
    hm = hm[[str(c) for c in cols]] if str(cols[0]) in hm.columns else hm[cols]
    fig = go.Figure(go.Heatmap(
        z=hm.values, x=[MONTHS[c - 1] for c in cols], y=hm.index,
        colorscale=C.HEAT,
        colorbar=dict(title=dict(text="bikes/h", side="top", font=dict(size=12, color=C.MUTED)), thickness=8, outlinewidth=0,
                      tickfont=dict(family=MONO, size=11, color=C.MUTED)),
        xgap=1.5, ygap=1.5,
        hovertemplate="%{x}, %{y}:00<br><b>%{z:,.0f}</b> bikes an hour on average<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="hour of day", dtick=3, showgrid=False)
    fig.update_xaxes(showgrid=False)
    fig.update_layout(height=440, title="Average rentals by hour and month, Dec 2017 to Sep 2018")
    return fig


@themed
def bullet(value: int, typical: float, axis_max: float, thresholds: dict) -> go.Figure:
    """Prediction as a bar, typical demand as a tick, demand bands behind it."""
    fig = go.Figure(go.Indicator(
        mode="gauge", value=value,
        gauge=dict(
            shape="bullet", axis=dict(range=[0, axis_max], tickcolor=C.RULE, tickfont=dict(color=C.MUTED, family=MONO, size=11)),
            bar=dict(color=C.GREEN, thickness=0.45),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, thresholds["q25"]], color=C.BANDS[0]),
                   dict(range=[thresholds["q25"], thresholds["q50"]], color=C.BANDS[1]),
                   dict(range=[thresholds["q50"], thresholds["q75"]], color=C.BANDS[2]),
                   dict(range=[thresholds["q75"], axis_max], color=C.BANDS[3])],
            threshold=dict(line=dict(color=C.TICK, width=3), thickness=0.9, value=typical),
        ),
        domain=dict(x=[0, 1], y=[0, 1]),
    ))
    fig.update_layout(height=96, margin=dict(l=18, r=22, t=14, b=30))
    return fig


@themed
def day_curve(preds, selected_hour: int, typical=None) -> go.Figure:
    hours = list(range(24))
    fig = go.Figure()
    if typical is not None:
        fig.add_scatter(x=hours, y=typical, name="usual for this kind of day", mode="lines",
                        line=dict(color=C.NEUTRAL, dash="dot", width=1.5),
                        hovertemplate="%{x}:00, usually %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=hours, y=preds, name="forecast", mode="lines", fill="tozeroy",
                    line=dict(color=C.GREEN, width=2.5, shape="spline", smoothing=0.6), fillcolor=C.GREEN_FILL,
                    hovertemplate="%{x}:00, <b>%{y:,.0f}</b> bikes<extra></extra>")
    fig.add_scatter(x=[selected_hour], y=[preds[selected_hour]], mode="markers", showlegend=False,
                    marker=dict(size=11, color=C.GREEN, line=dict(color=C.SURFACE, width=3)),
                    hovertemplate="%{x}:00, <b>%{y:,.0f}</b> bikes<extra></extra>")
    fig.update_xaxes(title="hour of day", dtick=3, range=[-0.5, 23.5])
    fig.update_yaxes(title="bikes per hour", rangemode="tozero")
    fig.update_layout(height=330)
    return fig


@themed
def sweep_curve(grid, preds, label, unit, current) -> go.Figure:
    fig = go.Figure(go.Scatter(x=grid, y=preds, mode="lines", line=dict(color=C.GREEN, width=2.5, shape="hv"),
                               hovertemplate=f"{label} %{{x:.1f}} {unit}<br><b>%{{y:,.0f}}</b> bikes an hour<extra></extra>"))
    fig.add_vline(x=current, line=dict(color=C.NEUTRAL, width=1.5, dash="dot"),
                  annotation_text="your setting", annotation_font_color=C.INK_SOFT, annotation_position="top")
    fig.update_xaxes(title=f"{label.lower()} ({unit})")
    fig.update_yaxes(title="forecast bikes per hour", rangemode="tozero")
    fig.update_layout(height=380)
    return fig


@themed
def ab_curves(a, b) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=list(range(24)), y=a, name="A", line=dict(color=C.GREEN, width=2.5, shape="spline", smoothing=0.6),
                    hovertemplate="%{x}:00, %{y:,.0f} bikes<extra>A</extra>")
    fig.add_scatter(x=list(range(24)), y=b, name="B", line=dict(color=C.NEUTRAL, width=2.5, shape="spline", smoothing=0.6),
                    hovertemplate="%{x}:00, %{y:,.0f} bikes<extra>B</extra>")
    fig.update_xaxes(title="hour of day", dtick=3)
    fig.update_yaxes(title="bikes per hour", rangemode="tozero")
    fig.update_layout(height=340)
    return fig


@themed
def model_bars(comp: pd.DataFrame) -> go.Figure:
    c = comp.sort_values("cv_mae_mean", ascending=True)
    colors = [C.GREEN if s else (C.NEUTRAL if k == "tuned" else C.NEUTRAL_SOFT) for s, k in zip(c.selected, c.kind)]
    fig = go.Figure(go.Bar(
        x=c.cv_mae_mean, y=c.label, orientation="h", marker_color=colors, width=0.6,
        error_x=dict(type="data", array=c.cv_mae_std, color=C.MUTED, thickness=1, width=3),
        hovertemplate="%{y}<br>average error <b>%{x:,.0f}</b> bikes an hour<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="average error (bikes per hour)", rangemode="tozero")
    fig.update_layout(height=300)
    return fig


@themed
def test_series(tp: pd.DataFrame) -> go.Figure:
    # Re-index to every hour so outage gaps show as breaks, not straight lines.
    full = tp.set_index("datetime").reindex(pd.date_range(tp.datetime.min(), tp.datetime.max(), freq="h"))
    fig = go.Figure()
    fig.add_scatter(x=full.index, y=full.actual, name="actual", line=dict(color=C.ACTUAL, width=1),
                    hovertemplate="%{x|%a %d %b, %H:00}<br>actual <b>%{y:,.0f}</b><extra></extra>")
    fig.add_scatter(x=full.index, y=full.predicted, name="forecast", line=dict(color=C.GREEN, width=1.25),
                    hovertemplate="%{x|%a %d %b, %H:00}<br>forecast <b>%{y:,.0f}</b><extra></extra>")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.07, bgcolor=C.SURFACE),
                     rangeselector=dict(buttons=[dict(count=7, label="1 week", step="day", stepmode="backward"),
                                                 dict(count=1, label="1 month", step="month", stepmode="backward"),
                                                 dict(step="all", label="all")],
                                        x=0, y=1.02, xanchor="left", yanchor="bottom",
                                        bgcolor=C.SURFACE, activecolor=C.ACTIVE, bordercolor=C.RULE, borderwidth=1,
                                        font=dict(color=C.INK)))
    fig.update_yaxes(title="bikes per hour")
    fig.update_layout(height=450, margin=dict(l=18, r=18, t=50, b=10))
    return fig


@themed
def scatter_pred(tp: pd.DataFrame) -> go.Figure:
    m = float(max(tp.actual.max(), tp.predicted.max()))
    fig = go.Figure(go.Scattergl(x=tp.actual, y=tp.predicted, mode="markers",
                                 marker=dict(size=4, color=C.GREEN, opacity=.35),
                                 hovertemplate="actual %{x:,.0f}<br>forecast %{y:,.0f}<extra></extra>"))
    fig.add_scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color=C.NEUTRAL, dash="dot", width=1.2), hoverinfo="skip")
    fig.add_annotation(x=m * .78, y=m * .9, text="perfect forecast", showarrow=False, font=dict(color=C.MUTED, size=12))
    fig.update_xaxes(title="actual bikes per hour"); fig.update_yaxes(title="forecast")
    fig.update_layout(height=360, showlegend=False)
    return fig


@themed
def residuals_by_hour(rh: pd.DataFrame) -> go.Figure:
    colors = [C.AMBER if v >= 0 else C.NEUTRAL for v in rh.mean_residual]
    fig = go.Figure(go.Bar(x=rh.hour, y=rh.mean_residual, marker_color=colors, customdata=rh.mae, width=0.6,
                           hovertemplate="%{x}:00<br>actual minus forecast <b>%{y:,.0f}</b><br>"
                                         "average error %{customdata:,.0f}<extra></extra>"))
    fig.update_xaxes(title="hour of day", dtick=3)
    fig.update_yaxes(title="actual minus forecast")
    fig.update_layout(height=320, title="Under-forecast by hour")
    return fig


@themed
def mae_by_month(mm: pd.DataFrame) -> go.Figure:
    labels = pd.to_datetime(mm.month).dt.strftime("%B")
    fig = go.Figure(go.Bar(x=labels, y=mm.mae, marker_color=[C.NEUTRAL if i == 0 else C.AMBER for i in range(len(mm))],
                           customdata=mm.n, width=0.55,
                           hovertemplate="%{x}<br>average error <b>%{y:,.0f}</b> bikes an hour<br>"
                                         "%{customdata} hours<extra></extra>"))
    fig.update_xaxes(type="category")
    fig.update_yaxes(title="average error (bikes per hour)")
    fig.update_layout(height=320, title="Average error by month")
    return fig


@themed
def importance(imp: pd.DataFrame) -> go.Figure:
    i = imp.sort_values("importance_mean")
    top = i.importance_mean.max()
    fig = go.Figure(go.Bar(x=i.importance_mean, y=i.label, orientation="h", width=0.6,
                           marker_color=[C.GREEN if v == top else C.NEUTRAL for v in i.importance_mean],
                           error_x=dict(type="data", array=i.importance_std, color=C.MUTED, thickness=1, width=3),
                           hovertemplate="%{y}: error rises by %{x:,.0f} bikes an hour when scrambled<extra></extra>"))
    fig.update_xaxes(title="how much worse the forecast gets when this input is scrambled (bikes per hour)")
    fig.update_layout(height=400)
    return fig


@themed
def cv_folds_animation(fold_info: list[dict]) -> go.Figure:
    """Step through expanding-window TimeSeriesSplit, then the final test block."""
    test = fold_info[0]["test"]

    def bars(k):
        rows = []
        for i, f in enumerate(fold_info):
            on = i <= k
            rows += [dict(y=f"Round {i + 1}", base=f["train"][0], x=f["train"][1] - f["train"][0],
                          color=C.NEUTRAL if on else C.OFF, name="learn from"),
                     dict(y=f"Round {i + 1}", base=f["val"][0], x=f["val"][1] - f["val"][0],
                          color=C.GREEN if on else C.OFF, name="check on")]
        on = k >= len(fold_info)
        rows += [dict(y="Final test", base=0, x=test[0], color=C.NEUTRAL if on else C.OFF, name="learn from"),
                 dict(y="Final test", base=test[0], x=test[1] - test[0], color=C.AMBER if on else C.OFF_TEST,
                      name="held-out test")]
        d = pd.DataFrame(rows)
        return go.Bar(y=d.y, x=d.x, base=d.base, orientation="h", marker_color=d.color, width=0.55,
                      hovertext=d.name, hovertemplate="%{hovertext}<extra></extra>")

    n = len(fold_info) + 1
    fig = go.Figure(data=[bars(0)], frames=[go.Frame(data=[bars(k)], name=str(k)) for k in range(n)])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="days since 1 December 2017", range=[0, test[1]])
    fig.update_layout(
        height=350, showlegend=False,
        updatemenus=[dict(type="buttons", x=0, y=-0.28, xanchor="left", direction="left", showactive=False,
                          bgcolor=C.SURFACE, bordercolor=C.RULE, font=dict(color=C.INK),
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(frame=dict(duration=900, redraw=True),
                                                         transition=dict(duration=250), fromcurrent=False)])])],
        sliders=[dict(active=0, x=0.12, len=0.88, y=-0.18, currentvalue=dict(visible=False),
                      bgcolor=C.SLIDER_BG, activebgcolor=C.GREEN, bordercolor=C.RULE, tickcolor=C.RULE,
                      font=dict(color=C.MUTED, family=MONO, size=11),
                      steps=[dict(label=(f"round {k + 1}" if k < n - 1 else "test"), method="animate",
                                  args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for k in range(n)])],
        margin=dict(l=18, r=18, t=10, b=100),
    )
    return fig


# ---------------------------------------------------------------- overview charts
@themed
def day_rhythm(typical: dict) -> go.Figure:
    """Average weekday vs weekend demand by hour (training data)."""
    h = list(range(24))
    fig = go.Figure()
    fig.add_scatter(x=h, y=typical["weekday"], name="weekdays", mode="lines",
                    line=dict(color=C.GREEN, width=2.5, shape="spline", smoothing=0.6),
                    fill="tozeroy", fillcolor=C.GREEN_FILL,
                    hovertemplate="weekday %{x}:00, <b>%{y:,.0f}</b> bikes<extra></extra>")
    fig.add_scatter(x=h, y=typical["weekend"], name="weekends", mode="lines",
                    line=dict(color=C.NEUTRAL, width=2, shape="spline", smoothing=0.6),
                    hovertemplate="weekend %{x}:00, <b>%{y:,.0f}</b> bikes<extra></extra>")
    wd = typical["weekday"]
    for hr, txt in [(8, "morning rush"), (18, "evening rush")]:
        fig.add_annotation(x=hr, y=wd[hr], text=f"<b>{hr:02d}:00</b>  {txt}", showarrow=True, arrowhead=0,
                           arrowcolor=C.RULE, ax=0, ay=-28, font=dict(color=C.INK_SOFT, size=12, family=MONO))
    fig.update_xaxes(title="hour of day", dtick=3, range=[-0.3, 23.3])
    fig.update_yaxes(title="average bikes per hour", rangemode="tozero")
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=36, b=12),
                      legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom"))
    return fig


@themed
def temperature_effect(bins: pd.DataFrame) -> go.Figure:
    """Average rentals per 3 °C temperature band (training data)."""
    best = bins.loc[bins["mean"].idxmax()]
    fig = go.Figure(go.Bar(
        x=bins["mid"], y=bins["mean"], width=2.6, customdata=bins["n"],
        marker=dict(color=[C.GREEN if v == bins["mean"].max() else C.NEUTRAL for v in bins["mean"]]),
        hovertemplate="%{x:.0f} °C<br><b>%{y:,.0f}</b> bikes an hour on average<br>%{customdata} hours<extra></extra>"))
    fig.add_annotation(x=best["mid"], y=best["mean"], text=f"best: around {best['mid']:.0f} °C", showarrow=True,
                       arrowhead=0, arrowcolor=C.RULE, ax=0, ay=-28, font=dict(color=C.INK_SOFT, size=12))
    fig.update_xaxes(title="temperature (°C)", dtick=6)
    fig.update_yaxes(title="average bikes per hour", rangemode="tozero")
    fig.update_layout(height=340, title="Warmer means busier, until it gets too hot")
    return fig
