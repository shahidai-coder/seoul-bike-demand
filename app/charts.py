"""All Plotly figures share one template so every chart matches the app."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

INK, INK_SOFT, MUTED, RULE = "#0F2A33", "#3F5961", "#6E858C", "#C9D6DA"
GREEN, GREEN_TINT, BLUE, AMBER, RUST = "#0F766E", "rgba(15,118,110,.12)", "#2F7FD1", "#E8920C", "#E2573A"
SURFACE, GRID = "#FFFFFF", "#EAF0F2"
FONT = "Public Sans, system-ui, sans-serif"

pio.templates["seoul"] = go.layout.Template(
    layout=dict(
        font=dict(family=FONT, color=INK, size=13),
        title=dict(font=dict(family="Bricolage Grotesque, " + FONT, size=16, color=INK), x=0, xanchor="left",
                   xref="container", pad=dict(l=18, t=6)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[GREEN, BLUE, AMBER, RUST, MUTED],
        xaxis=dict(gridcolor=GRID, zerolinecolor=RULE, linecolor=RULE, tickcolor=RULE, automargin=True,
                   title=dict(standoff=10)),
        yaxis=dict(gridcolor=GRID, zerolinecolor=RULE, linecolor=RULE, tickcolor=RULE, automargin=True,
                   title=dict(standoff=10)),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=RULE, font=dict(color=INK, family=FONT)),
        margin=dict(l=18, r=18, t=44, b=10),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right", bgcolor="rgba(0,0,0,0)"),
    )
)
pio.templates.default = "seoul"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NOBAR = {"displayModeBar": False}


def heatmap(hm: pd.DataFrame) -> go.Figure:
    # Chronological order of the training year: Dec 2017 first, then Jan..Sep 2018.
    cols = sorted((int(c) for c in hm.columns), key=lambda m: (m < 12, m))
    hm = hm[[str(c) for c in cols]] if str(cols[0]) in hm.columns else hm[cols]
    fig = go.Figure(go.Heatmap(
        z=hm.values, x=[MONTHS[c - 1] for c in cols], y=hm.index,
        colorscale=[[0, "#F1F6F7"], [0.25, "#B9E4DE"], [0.6, "#2BB3A3"], [0.85, "#0F766E"], [1, "#083F44"]],
        colorbar=dict(title=dict(text="bikes/h", side="top"), thickness=10, outlinewidth=0),
        xgap=1.5, ygap=1.5,
        hovertemplate="%{x}, %{y}:00<br><b>%{z:,.0f}</b> bikes an hour on average<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="hour of day", dtick=3, showgrid=False)
    fig.update_xaxes(showgrid=False)
    fig.update_layout(height=440, title="Average rentals by hour and month, Dec 2017 to Sep 2018")
    return fig


def bullet(value: int, typical: float, axis_max: float, thresholds: dict) -> go.Figure:
    """Prediction as a bar, typical demand as a tick, demand bands behind it."""
    fig = go.Figure(go.Indicator(
        mode="gauge", value=value,
        gauge=dict(
            shape="bullet", axis=dict(range=[0, axis_max], tickcolor=RULE, tickfont=dict(color=MUTED)),
            bar=dict(color=GREEN, thickness=0.45),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, thresholds["q25"]], color="#F1F6F7"),
                   dict(range=[thresholds["q25"], thresholds["q50"]], color="#E4EEF0"),
                   dict(range=[thresholds["q50"], thresholds["q75"]], color="#D6E5E8"),
                   dict(range=[thresholds["q75"], axis_max], color="#C7DCE0")],
            threshold=dict(line=dict(color=AMBER, width=4), thickness=0.9, value=typical),
        ),
        domain=dict(x=[0, 1], y=[0, 1]),
    ))
    fig.update_layout(height=96, margin=dict(l=18, r=22, t=14, b=30))
    return fig


def day_curve(preds, selected_hour: int, typical=None) -> go.Figure:
    hours = list(range(24))
    fig = go.Figure()
    if typical is not None:
        fig.add_scatter(x=hours, y=typical, name="usual for this kind of day", mode="lines",
                        line=dict(color=MUTED, dash="dot", width=2),
                        hovertemplate="%{x}:00, usually %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=hours, y=preds, name="forecast", mode="lines", fill="tozeroy",
                    line=dict(color=GREEN, width=3, shape="spline", smoothing=0.6), fillcolor="rgba(15,118,110,.10)",
                    hovertemplate="%{x}:00, <b>%{y:,.0f}</b> bikes<extra></extra>")
    fig.add_scatter(x=[selected_hour], y=[preds[selected_hour]], mode="markers", showlegend=False,
                    marker=dict(size=13, color=GREEN, line=dict(color="#FFFFFF", width=3)),
                    hovertemplate="%{x}:00, <b>%{y:,.0f}</b> bikes<extra></extra>")
    fig.update_xaxes(title="hour of day", dtick=3, range=[-0.5, 23.5])
    fig.update_yaxes(title="bikes per hour", rangemode="tozero")
    fig.update_layout(height=330)
    return fig


def sweep_curve(grid, preds, label, unit, current) -> go.Figure:
    fig = go.Figure(go.Scatter(x=grid, y=preds, mode="lines", line=dict(color=GREEN, width=3, shape="hv"),
                               hovertemplate=f"{label} %{{x:.1f}} {unit}<br><b>%{{y:,.0f}}</b> bikes an hour<extra></extra>"))
    fig.add_vline(x=current, line=dict(color=AMBER, width=1.5, dash="dot"),
                  annotation_text="your setting", annotation_font_color=INK_SOFT, annotation_position="top")
    fig.update_xaxes(title=f"{label.lower()} ({unit})")
    fig.update_yaxes(title="forecast bikes per hour", rangemode="tozero")
    fig.update_layout(height=380)
    return fig


def ab_curves(a, b) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=list(range(24)), y=a, name="A", line=dict(color=GREEN, width=3, shape="spline", smoothing=0.6),
                    hovertemplate="%{x}:00, %{y:,.0f} bikes<extra>A</extra>")
    fig.add_scatter(x=list(range(24)), y=b, name="B", line=dict(color=BLUE, width=3, shape="spline", smoothing=0.6),
                    hovertemplate="%{x}:00, %{y:,.0f} bikes<extra>B</extra>")
    fig.update_xaxes(title="hour of day", dtick=3)
    fig.update_yaxes(title="bikes per hour", rangemode="tozero")
    fig.update_layout(height=340)
    return fig


def model_bars(comp: pd.DataFrame) -> go.Figure:
    c = comp.sort_values("cv_mae_mean", ascending=True)
    colors = [GREEN if s else ("#8FBFB9" if k == "tuned" else "#C9D6DA") for s, k in zip(c.selected, c.kind)]
    fig = go.Figure(go.Bar(
        x=c.cv_mae_mean, y=c.label, orientation="h", marker_color=colors,
        error_x=dict(type="data", array=c.cv_mae_std, color=INK_SOFT, thickness=1.2, width=4),
        hovertemplate="%{y}<br>average error <b>%{x:,.0f}</b> bikes an hour<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="average error (bikes per hour)", rangemode="tozero")
    fig.update_layout(height=300)
    return fig


def test_series(tp: pd.DataFrame) -> go.Figure:
    # Re-index to every hour so outage gaps show as breaks, not straight lines.
    full = tp.set_index("datetime").reindex(pd.date_range(tp.datetime.min(), tp.datetime.max(), freq="h"))
    fig = go.Figure()
    fig.add_scatter(x=full.index, y=full.actual, name="actual", line=dict(color="#A9BCC2", width=1.2),
                    hovertemplate="%{x|%a %d %b, %H:00}<br>actual <b>%{y:,.0f}</b><extra></extra>")
    fig.add_scatter(x=full.index, y=full.predicted, name="forecast", line=dict(color=GREEN, width=1.4),
                    hovertemplate="%{x|%a %d %b, %H:00}<br>forecast <b>%{y:,.0f}</b><extra></extra>")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.07, bgcolor=SURFACE),
                     rangeselector=dict(buttons=[dict(count=7, label="1 week", step="day", stepmode="backward"),
                                                 dict(count=1, label="1 month", step="month", stepmode="backward"),
                                                 dict(step="all", label="all")],
                                        x=0, y=1.02, xanchor="left", yanchor="bottom",
                                        bgcolor=SURFACE, activecolor="#E1F3F0", bordercolor=RULE, borderwidth=1,
                                        font=dict(color=INK)))
    fig.update_yaxes(title="bikes per hour")
    fig.update_layout(height=450, margin=dict(l=18, r=18, t=50, b=10))
    return fig


def scatter_pred(tp: pd.DataFrame) -> go.Figure:
    m = float(max(tp.actual.max(), tp.predicted.max()))
    fig = go.Figure(go.Scattergl(x=tp.actual, y=tp.predicted, mode="markers",
                                 marker=dict(size=5, color=GREEN, opacity=.3),
                                 hovertemplate="actual %{x:,.0f}<br>forecast %{y:,.0f}<extra></extra>"))
    fig.add_scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color=AMBER, dash="dot", width=1.2), hoverinfo="skip")
    fig.add_annotation(x=m * .78, y=m * .9, text="perfect forecast", showarrow=False, font=dict(color=MUTED, size=12))
    fig.update_xaxes(title="actual bikes per hour"); fig.update_yaxes(title="forecast")
    fig.update_layout(height=360, showlegend=False)
    return fig


def residuals_by_hour(rh: pd.DataFrame) -> go.Figure:
    colors = [RUST if v >= 0 else BLUE for v in rh.mean_residual]
    fig = go.Figure(go.Bar(x=rh.hour, y=rh.mean_residual, marker_color=colors, customdata=rh.mae,
                           hovertemplate="%{x}:00<br>actual minus forecast <b>%{y:,.0f}</b><br>"
                                         "average error %{customdata:,.0f}<extra></extra>"))
    fig.update_xaxes(title="hour of day", dtick=3)
    fig.update_yaxes(title="actual minus forecast")
    fig.update_layout(height=320, title="Under-forecast by hour")
    return fig


def mae_by_month(mm: pd.DataFrame) -> go.Figure:
    labels = pd.to_datetime(mm.month).dt.strftime("%B")
    fig = go.Figure(go.Bar(x=labels, y=mm.mae, marker_color=[GREEN if i == 0 else RUST for i in range(len(mm))],
                           customdata=mm.n, width=0.55,
                           hovertemplate="%{x}<br>average error <b>%{y:,.0f}</b> bikes an hour<br>"
                                         "%{customdata} hours<extra></extra>"))
    fig.update_xaxes(type="category")
    fig.update_yaxes(title="average error (bikes per hour)")
    fig.update_layout(height=320, title="Average error by month")
    return fig


def importance(imp: pd.DataFrame) -> go.Figure:
    i = imp.sort_values("importance_mean")
    fig = go.Figure(go.Bar(x=i.importance_mean, y=i.label, orientation="h", marker_color=GREEN,
                           error_x=dict(type="data", array=i.importance_std, color=INK_SOFT, width=3),
                           hovertemplate="%{y}: error rises by %{x:,.0f} bikes an hour when scrambled<extra></extra>"))
    fig.update_xaxes(title="how much worse the forecast gets when this input is scrambled (bikes per hour)")
    fig.update_layout(height=400)
    return fig


def cv_folds_animation(fold_info: list[dict]) -> go.Figure:
    """Step through expanding-window TimeSeriesSplit, then the final test block."""
    test = fold_info[0]["test"]

    def bars(k):
        rows = []
        for i, f in enumerate(fold_info):
            on = i <= k
            rows += [dict(y=f"Round {i + 1}", base=f["train"][0], x=f["train"][1] - f["train"][0],
                          color=GREEN if on else "#E1ECEE", name="learn from"),
                     dict(y=f"Round {i + 1}", base=f["val"][0], x=f["val"][1] - f["val"][0],
                          color=BLUE if on else "#E1ECEE", name="check on")]
        on = k >= len(fold_info)
        rows += [dict(y="Final test", base=0, x=test[0], color=GREEN if on else "#E1ECEE", name="learn from"),
                 dict(y="Final test", base=test[0], x=test[1] - test[0], color=AMBER if on else "#F6EAD3",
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
                          bgcolor=SURFACE, bordercolor=GREEN, font=dict(color=INK),
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(frame=dict(duration=900, redraw=True),
                                                         transition=dict(duration=250), fromcurrent=False)])])],
        sliders=[dict(active=0, x=0.12, len=0.88, y=-0.18, currentvalue=dict(visible=False),
                      bgcolor="#EAF1F3", activebgcolor=GREEN, bordercolor=RULE, tickcolor=RULE,
                      font=dict(color=INK_SOFT),
                      steps=[dict(label=(f"round {k + 1}" if k < n - 1 else "test"), method="animate",
                                  args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for k in range(n)])],
        margin=dict(l=18, r=18, t=10, b=100),
    )
    return fig


# ---------------------------------------------------------------- overview charts
def day_rhythm(typical: dict) -> go.Figure:
    """Average weekday vs weekend demand by hour (training data)."""
    h = list(range(24))
    fig = go.Figure()
    fig.add_scatter(x=h, y=typical["weekday"], name="weekdays", mode="lines",
                    line=dict(color=GREEN, width=3.5, shape="spline", smoothing=0.6),
                    fill="tozeroy", fillcolor="rgba(15,118,110,.08)",
                    hovertemplate="weekday %{x}:00, <b>%{y:,.0f}</b> bikes<extra></extra>")
    fig.add_scatter(x=h, y=typical["weekend"], name="weekends", mode="lines",
                    line=dict(color=AMBER, width=3, shape="spline", smoothing=0.6),
                    hovertemplate="weekend %{x}:00, <b>%{y:,.0f}</b> bikes<extra></extra>")
    wd = typical["weekday"]
    for hr, txt in [(8, "morning rush"), (18, "evening rush")]:
        fig.add_annotation(x=hr, y=wd[hr], text=txt, showarrow=True, arrowhead=0, arrowcolor=MUTED,
                           ax=0, ay=-30, font=dict(color=INK_SOFT, size=12))
    fig.update_xaxes(title="hour of day", dtick=3, range=[-0.3, 23.3])
    fig.update_yaxes(title="average bikes per hour", rangemode="tozero")
    fig.update_layout(height=360, margin=dict(l=18, r=18, t=30, b=10),
                      legend=dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom"))
    return fig


def temperature_effect(bins: pd.DataFrame) -> go.Figure:
    """Average rentals per 3 °C temperature band (training data)."""
    best = bins.loc[bins["mean"].idxmax()]
    fig = go.Figure(go.Bar(
        x=bins["mid"], y=bins["mean"], width=2.6, customdata=bins["n"],
        marker=dict(color=bins["mean"], colorscale=[[0, "#9CC3E6"], [0.5, "#2BB3A3"], [1, "#E8920C"]]),
        hovertemplate="%{x:.0f} °C<br><b>%{y:,.0f}</b> bikes an hour on average<br>%{customdata} hours<extra></extra>"))
    fig.add_annotation(x=best["mid"], y=best["mean"], text=f"best: around {best['mid']:.0f} °C", showarrow=True,
                       arrowhead=0, arrowcolor=MUTED, ax=0, ay=-28, font=dict(color=INK, size=12))
    fig.update_xaxes(title="temperature (°C)", dtick=6)
    fig.update_yaxes(title="average bikes per hour", rangemode="tozero")
    fig.update_layout(height=340, title="Warmer means busier, until it gets too hot")
    return fig
