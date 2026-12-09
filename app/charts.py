"""All Plotly figures share one template so every chart looks like the app."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

TEAL, AMBER, CORAL, MUTED, TEXT, GRID = "#00D1B2", "#F5A524", "#FF6B6B", "#8A94AD", "#E6EAF2", "#1F2A44"
SLATE = "#4A5878"

pio.templates["seoul"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=13),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        colorway=[TEAL, AMBER, "#7AA2F7", CORAL, "#C3A6FF", MUTED],
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
        hoverlabel=dict(bgcolor="#131A2E", bordercolor=TEAL, font=dict(color=TEXT)),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        transition=dict(duration=400, easing="cubic-in-out"),
    )
)
pio.templates.default = "seoul"

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def heatmap(hm: pd.DataFrame) -> go.Figure:
    cols = [int(c) for c in hm.columns]
    fig = go.Figure(go.Heatmap(
        z=hm.values, x=[MONTHS[c - 1] for c in cols], y=hm.index,
        colorscale=[[0, "#0B1020"], [0.35, "#0F5E63"], [0.7, TEAL], [1, "#F5E58A"]],
        colorbar=dict(title="bikes/h", thickness=12),
        hovertemplate="%{x}, %{y}:00<br><b>%{z:,.0f}</b> bikes/hour<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="hour", dtick=3)
    fig.update_layout(height=430, title="Mean rentals by hour × month (training data)")
    return fig


def gauge(value: int, typical: float, axis_max: float, thresholds: dict) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+delta", value=value,
        delta=dict(reference=typical, valueformat=",.0f", increasing=dict(color=TEAL),
                   decreasing=dict(color=CORAL), suffix=" vs typical", font=dict(size=26)),
        gauge=dict(
            axis=dict(range=[0, axis_max], tickcolor=MUTED),
            bar=dict(color=TEAL, thickness=0.28), bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[0, thresholds["q25"]], color="#141C33"),
                   dict(range=[thresholds["q25"], thresholds["q50"]], color="#16263D"),
                   dict(range=[thresholds["q50"], thresholds["q75"]], color="#1A3246"),
                   dict(range=[thresholds["q75"], axis_max], color="#203B4F")],
            threshold=dict(line=dict(color=AMBER, width=3), thickness=0.8, value=typical),
        ),
    ))
    fig.update_layout(height=260, margin=dict(l=45, r=45, t=25, b=5))
    return fig


def day_curve(preds, selected_hour: int, typical=None, name="Predicted") -> go.Figure:
    hours = list(range(24))
    fig = go.Figure()
    if typical is not None:
        fig.add_scatter(x=hours, y=typical, name="Typical (training mean)", mode="lines",
                        line=dict(color=MUTED, dash="dot"),
                        hovertemplate="%{x}:00 — %{y:,.0f} bikes/hour<extra>typical</extra>")
    fig.add_scatter(x=hours, y=preds, name=name, mode="lines", fill="tozeroy",
                    line=dict(color=TEAL, width=3, shape="spline"), fillcolor="rgba(0,209,178,.15)",
                    hovertemplate="%{x}:00 — <b>%{y:,.0f}</b> bikes/hour<extra></extra>")
    fig.add_scatter(x=[selected_hour], y=[preds[selected_hour]], mode="markers", name="Selected hour",
                    marker=dict(size=14, color=AMBER, line=dict(color="#0B1020", width=2)),
                    hovertemplate="%{x}:00 — <b>%{y:,.0f}</b> bikes/hour<extra>selected</extra>")
    fig.add_vline(x=selected_hour, line=dict(color=AMBER, width=1, dash="dash"))
    fig.update_xaxes(title="hour of day", dtick=2, range=[-0.5, 23.5])
    fig.update_yaxes(title="bikes/hour", rangemode="tozero")
    fig.update_layout(height=340, title="Predicted demand across the whole day")
    return fig


def sweep_curve(grid, preds, label, unit, current) -> go.Figure:
    fig = go.Figure(go.Scatter(x=grid, y=preds, mode="lines", line=dict(color=TEAL, width=3),
                               fill="tozeroy", fillcolor="rgba(0,209,178,.12)",
                               hovertemplate=f"{label}: %{{x:.1f}} {unit}<br><b>%{{y:,.0f}}</b> bikes/hour<extra></extra>"))
    fig.add_vline(x=current, line=dict(color=AMBER, dash="dash"),
                  annotation_text="current", annotation_font_color=AMBER)
    fig.update_xaxes(title=f"{label} ({unit})")
    fig.update_yaxes(title="predicted bikes/hour", rangemode="tozero")
    fig.update_layout(height=380, title=f"Predicted demand as {label.lower()} varies (others held fixed)")
    return fig


def ab_curves(a, b) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=list(range(24)), y=a, name="Scenario A", line=dict(color=TEAL, width=3, shape="spline"),
                    hovertemplate="%{x}:00 — %{y:,.0f} bikes/hour<extra>A</extra>")
    fig.add_scatter(x=list(range(24)), y=b, name="Scenario B", line=dict(color=AMBER, width=3, shape="spline"),
                    hovertemplate="%{x}:00 — %{y:,.0f} bikes/hour<extra>B</extra>")
    fig.update_xaxes(title="hour of day", dtick=2)
    fig.update_yaxes(title="bikes/hour", rangemode="tozero")
    fig.update_layout(height=360, title="24-hour curves: A vs B")
    return fig


def model_bars(comp: pd.DataFrame) -> go.Figure:
    c = comp.sort_values("cv_mae_mean", ascending=True)
    colors = [TEAL if s else (SLATE if k == "tuned" else MUTED) for s, k in zip(c.selected, c.kind)]
    fig = go.Figure(go.Bar(
        x=c.cv_mae_mean, y=c.label, orientation="h", marker_color=colors,
        error_x=dict(type="data", array=c.cv_mae_std, color=MUTED, thickness=1.2),
        hovertemplate="%{y}<br>CV MAE <b>%{x:,.1f}</b> bikes/hour<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="CV MAE (bikes/hour), error bars = ±1 std across 5 folds", rangemode="tozero")
    fig.update_layout(height=320, title="Cross-validated MAE (lower is better)")
    return fig


def test_series(tp: pd.DataFrame) -> go.Figure:
    # Re-index to every hour so non-functioning gaps show as breaks, not straight lines.
    full = tp.set_index("datetime").reindex(
        pd.date_range(tp.datetime.min(), tp.datetime.max(), freq="h"))
    fig = go.Figure()
    fig.add_scatter(x=full.index, y=full.actual, name="Actual", line=dict(color="#B9C3D9", width=1),
                    hovertemplate="%{x|%d %b %H:00}<br>actual <b>%{y:,.0f}</b><extra></extra>")
    fig.add_scatter(x=full.index, y=full.predicted, name="Predicted", line=dict(color=TEAL, width=1.4),
                    hovertemplate="%{x|%d %b %H:00}<br>predicted <b>%{y:,.0f}</b><extra></extra>")
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.08, bgcolor="#131A2E"),
                     rangeselector=dict(buttons=[dict(count=7, label="1w", step="day", stepmode="backward"),
                                                 dict(count=1, label="1m", step="month", stepmode="backward"),
                                                 dict(step="all", label="all")],
                                        x=0, y=1.02, xanchor="left", yanchor="bottom",
                                        bgcolor="#131A2E", activecolor="#1F2A44", font=dict(color=TEXT)))
    fig.update_yaxes(title="bikes/hour")
    fig.update_layout(height=470, title=dict(text="Held-out test period: actual vs predicted", y=0.98),
                      margin=dict(l=10, r=10, t=80, b=10),
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom"))
    return fig


def scatter_pred(tp: pd.DataFrame) -> go.Figure:
    m = float(max(tp.actual.max(), tp.predicted.max()))
    fig = go.Figure(go.Scattergl(x=tp.actual, y=tp.predicted, mode="markers",
                                 marker=dict(size=5, color=TEAL, opacity=.35),
                                 hovertemplate="actual %{x:,.0f}<br>predicted %{y:,.0f}<extra></extra>"))
    fig.add_scatter(x=[0, m], y=[0, m], mode="lines", line=dict(color=AMBER, dash="dash"), name="y = x",
                    hoverinfo="skip")
    fig.update_xaxes(title="actual bikes/hour"); fig.update_yaxes(title="predicted bikes/hour")
    fig.update_layout(height=380, title="Predicted vs actual", showlegend=False)
    return fig


def residuals_by_hour(rh: pd.DataFrame) -> go.Figure:
    colors = [TEAL if v >= 0 else CORAL for v in rh.mean_residual]
    fig = go.Figure(go.Bar(x=rh.hour, y=rh.mean_residual, marker_color=colors,
                           customdata=rh.mae,
                           hovertemplate="%{x}:00<br>mean residual <b>%{y:,.0f}</b><br>MAE %{customdata:,.0f}<extra></extra>"))
    fig.update_xaxes(title="hour", dtick=2); fig.update_yaxes(title="actual − predicted (bikes/hour)")
    fig.update_layout(height=340, title="Mean residual by hour (positive = under-prediction)")
    return fig


def mae_by_month(mm: pd.DataFrame) -> go.Figure:
    labels = pd.to_datetime(mm.month).dt.strftime("%b %Y")
    fig = go.Figure(go.Bar(x=labels, y=mm.mae, marker_color=AMBER, customdata=mm.n,
                           hovertemplate="%{x}<br>MAE <b>%{y:,.0f}</b> bikes/hour<br>%{customdata} hours<extra></extra>"))
    fig.update_xaxes(type="category")
    fig.update_yaxes(title="MAE (bikes/hour)")
    fig.update_layout(height=340, title="Test MAE by month")
    return fig


def importance(imp: pd.DataFrame) -> go.Figure:
    i = imp.sort_values("importance_mean")
    fig = go.Figure(go.Bar(x=i.importance_mean, y=i.label, orientation="h", marker_color=TEAL,
                           error_x=dict(type="data", array=i.importance_std, color=MUTED),
                           hovertemplate="%{y}<br>+%{x:,.1f} bikes/hour MAE when shuffled<extra></extra>"))
    fig.update_xaxes(title="increase in test MAE when the input is shuffled (bikes/hour)")
    fig.update_layout(height=420, title="Permutation importance (held-out test, 10 repeats)")
    return fig


def cv_folds_animation(fold_info: list[dict]) -> go.Figure:
    """Stepped animation of expanding-window TimeSeriesSplit + final test block.
    fold_info: [{'train': (start, end), 'val': (start, end)}...] as day offsets."""
    test = fold_info[0]["test"]
    total = test[1]

    def bars(k):
        rows = []
        for i, f in enumerate(fold_info):
            y = f"Fold {i + 1}"
            active = i <= k
            rows.append(dict(y=y, base=f["train"][0], x=f["train"][1] - f["train"][0],
                             color=TEAL if active else "#16263D", name="train"))
            rows.append(dict(y=y, base=f["val"][0], x=f["val"][1] - f["val"][0],
                             color=AMBER if active else "#2A2A33", name="validate"))
        rows.append(dict(y="Final", base=0, x=test[0], color=TEAL if k >= len(fold_info) else "#16263D",
                         name="train"))
        rows.append(dict(y="Final", base=test[0], x=test[1] - test[0],
                         color=CORAL if k >= len(fold_info) else "#2A2A33", name="test"))
        df = pd.DataFrame(rows)
        return go.Bar(y=df.y, x=df.x, base=df.base, orientation="h", marker_color=df.color,
                      hovertext=df.name, hovertemplate="%{hovertext}<extra></extra>", width=0.6)

    n = len(fold_info) + 1
    fig = go.Figure(data=[bars(0)], frames=[go.Frame(data=[bars(k)], name=str(k)) for k in range(n)])
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="days since 1 Dec 2017", range=[0, total])
    fig.update_layout(
        height=360, showlegend=False,
        title="TimeSeriesSplit: teal = train · amber = validate · coral = test (touched once)",
        updatemenus=[dict(type="buttons", x=0, y=-0.25, xanchor="left", direction="left",
                          bgcolor=TEAL, bordercolor=TEAL, font=dict(color="#0B1020", size=13),
                          buttons=[dict(label="▶ Play", method="animate",
                                        args=[None, dict(frame=dict(duration=900, redraw=True),
                                                         transition=dict(duration=300), fromcurrent=False)])])],
        sliders=[dict(active=0, x=0.15, len=0.85, y=-0.15, currentvalue=dict(prefix="Step: "),
                      steps=[dict(label=(f"fold {k + 1}" if k < n - 1 else "final test"), method="animate",
                                  args=[[str(k)], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
                             for k in range(n)])],
        margin=dict(l=10, r=10, t=50, b=90),
    )
    return fig
