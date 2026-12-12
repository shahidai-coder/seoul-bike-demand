"""Small HTML building blocks and CSS injection."""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"

_e = html.escape


def html_block(s: str):
    st.markdown(s, unsafe_allow_html=True)


THEMES = {
    "dark": {
        "paper": "#0B1A1F", "card": "#11252C", "tint": "#173039", "line": "#22414B", "line-2": "#2F5561",
        "ink": "#E6F0F1", "ink-soft": "#AFC3C7", "muted": "#7F979C",
        "leaf": "#2DD4BF", "leaf-dark": "#5EEAD4", "leaf-2": "#14B8A6", "leaf-tint": "rgba(45,212,191,.12)",
        "leaf-line": "rgba(45,212,191,.35)", "on-leaf": "#062A2A",
        "sun": "#F5A524", "sun-tint": "rgba(245,165,36,.12)", "sun-ink": "#FBBF5A", "sun-line": "rgba(245,165,36,.35)",
        "note-ink": "#F3D9A8", "note-strong": "#FFE7B8",
        "sky": "#60A5FA", "sky-tint": "rgba(96,165,250,.13)", "sky-ink": "#93C5FD", "clay": "#F87171", "cold": "#93C5FD",
        "header-bg": "rgba(11,26,31,.86)", "glow-1": "rgba(45,212,191,.10)", "glow-2": "rgba(96,165,250,.07)",
        "shadow": "0 1px 2px rgba(0,0,0,.25), 0 4px 16px rgba(0,0,0,.25)",
        "shadow-lg": "0 2px 4px rgba(0,0,0,.3), 0 12px 32px rgba(0,0,0,.35)",
    },
    "light": {
        "paper": "#F3F6F7", "card": "#FFFFFF", "tint": "#EAF1F3", "line": "#DDE6E9", "line-2": "#C9D6DA",
        "ink": "#0F2A33", "ink-soft": "#3F5961", "muted": "#6E858C",
        "leaf": "#0F766E", "leaf-dark": "#0B5C56", "leaf-2": "#2BB3A3", "leaf-tint": "#E1F3F0",
        "leaf-line": "#BFE3DD", "on-leaf": "#FFFFFF",
        "sun": "#E8920C", "sun-tint": "#FEF3DF", "sun-ink": "#8A520A", "sun-line": "#F6D9A6",
        "note-ink": "#5E4318", "note-strong": "#4A3208",
        "sky": "#2F7FD1", "sky-tint": "#E5F0FB", "sky-ink": "#1E5E9E", "clay": "#E2573A", "cold": "#9CC3E6",
        "header-bg": "rgba(255,255,255,.86)", "glow-1": "rgba(43,179,163,.12)", "glow-2": "rgba(47,127,209,.08)",
        "shadow": "0 1px 2px rgba(15,42,51,.05), 0 4px 16px rgba(15,42,51,.06)",
        "shadow-lg": "0 2px 4px rgba(15,42,51,.05), 0 12px 32px rgba(15,42,51,.10)",
    },
}
FONT_VARS = ('--body: "Public Sans", system-ui, -apple-system, "Segoe UI", sans-serif; '
             '--display: "Bricolage Grotesque", "Public Sans", system-ui, sans-serif;')

# Streamlit's own widgets follow config.toml, which is dark. In light mode these rules repaint them.
LIGHT_WIDGETS = """
.stApp, .stApp p, .stApp li, .stApp label, .stApp span { color: inherit; }
.stApp { color: var(--ink) !important; background-color: var(--paper) !important; }
[data-testid="stHeader"] nav a p, [data-testid="stHeader"] nav a span, [data-testid="stTopNavLinkContainer"] p { color: var(--ink) !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] { color: var(--ink) !important; }
[data-testid="stDateInputField"] { background-color: var(--tint) !important; border-color: var(--line) !important; }
[data-testid="stDateInputField"] *, [data-testid="stDateInput"] input { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; background-color: transparent !important; }
[data-testid="stDateInputField"] svg { color: var(--muted) !important; }
[data-testid="stCheckbox"] label > div:not([data-testid]) { background-color: var(--line-2) !important; }
[data-testid="stCheckbox"] label > div:not([data-testid]) > div { background-color: #fff !important; }
[data-testid="stCheckbox"] label[data-selected] > div:not([data-testid]) { background-color: var(--leaf) !important; }
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div { background-color: var(--tint) !important; border-color: var(--line) !important; }
[data-baseweb="input"] input, [data-baseweb="base-input"] input { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; }
[data-baseweb="popover"] > div, [data-baseweb="calendar"], [data-baseweb="menu"], [data-baseweb="calendar"] > div { background-color: var(--card) !important; color: var(--ink) !important; }
[data-baseweb="calendar"] * { color: var(--ink); }
[data-baseweb="calendar"] [aria-selected="true"] div { color: var(--on-leaf) !important; }
[data-baseweb="calendar"] button svg, [data-baseweb="calendar"] svg { fill: var(--ink) !important; color: var(--ink) !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--leaf) !important; }
[data-baseweb="slider"] [role="slider"] { background-color: var(--leaf) !important; box-shadow: none !important; }
[data-baseweb="checkbox"] > div:first-child, [data-baseweb="checkbox"] [role="switch"] + div { background-color: var(--line-2) !important; }
[data-baseweb="checkbox"] input:checked + div, [data-baseweb="checkbox"] input:checked ~ div:first-child { background-color: var(--leaf) !important; }
[data-testid="stExpander"] details, [data-testid="stExpander"] summary { background-color: var(--card) !important; color: var(--ink) !important; }
[data-testid="stExpander"] summary svg { color: var(--ink) !important; fill: var(--ink) !important; }
[data-testid="stCode"] pre, [data-testid="stCode"] code, .stCode pre { background-color: var(--tint) !important; color: var(--ink) !important; }
[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] { color: var(--ink-soft) !important; }
[data-testid="stMetricDelta"] { color: var(--ink-soft) !important; }
[data-testid="stMetricDelta"] svg { fill: var(--ink-soft) !important; }
[data-testid="stToast"] { background-color: var(--card) !important; color: var(--ink) !important; border: 1px solid var(--line); }
[data-testid="stTooltipIcon"] svg, [data-testid="stTooltipHoverTarget"] svg { color: var(--muted) !important; stroke: var(--muted) !important; }
[data-testid="stTooltipContent"] { background-color: var(--card) !important; color: var(--ink) !important; }
[data-testid="stButtonGroup"] button { background-color: var(--card) !important; color: var(--ink) !important; border-color: var(--line) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind$="Active"] {
  background-color: var(--leaf-tint) !important; color: var(--leaf-dark) !important; border-color: var(--leaf) !important; }
[data-testid="stButtonGroup"] button p { color: inherit !important; }
.stButton > button p { color: inherit !important; }
[data-testid="stMarkdownContainer"] code { background: var(--tint) !important; color: var(--leaf-dark) !important; }
"""


def theme_mode() -> str:
    return st.session_state.get("ui_theme", "dark")


def inject_css():
    mode = theme_mode()
    vars_ = " ".join(f"--{k}: {v};" for k, v in THEMES[mode].items())
    css = CSS_PATH.read_text() if CSS_PATH.exists() else ""
    extra = LIGHT_WIDGETS if mode == "light" else ""
    html_block(f"<style>:root {{ {vars_} {FONT_VARS} color-scheme: {mode}; }}\n{css}\n{extra}</style>")


def theme_toggle():
    """Flips the session's theme and reruns."""
    dark = theme_mode() == "dark"

    def flip():
        st.session_state["ui_theme"] = "light" if dark else "dark"

    # Sits in the page (right-aligned above the content), not in the top bar: on Streamlit Cloud the
    # top-right corner belongs to Streamlit's own toolbar (Share, menu…).
    with st.container(key="theme_toggle", horizontal=True, horizontal_alignment="right"):
        st.button("Light" if dark else "Dark", icon=":material/light_mode:" if dark else ":material/dark_mode:",
                  on_click=flip)


def page_head(eyebrow: str, title: str, text: str = ""):
    p = f"<p>{text}</p>" if text else ""
    html_block(f'<div class="page-head"><div class="eyebrow">{_e(eyebrow)}</div><h1>{_e(title)}</h1>{p}</div>')


def section(title: str, sub: str = "", num: str = ""):
    s = f'<div class="sub">{sub}</div>' if sub else ""
    n = f'<div class="num">{_e(num)}</div>' if num else ""
    html_block(f'<div class="sec"><div><h2>{_e(title)}</h2>{s}</div>{n}</div>')


def hero(kicker: str, title_html: str, text: str, ctas: list[tuple[str, object]], art: list[str]):
    """A keyed container styled as the hero. Buttons are st.page_link, so they switch pages without a reload."""
    with st.container(key="hero"):
        left, right = st.columns([1.35, 1], gap="large", vertical_alignment="center")
        with left:
            html_block(f'<div class="hero-text"><div class="kicker">{_e(kicker)}</div><h1>{title_html}</h1>'
                       f'<p>{_e(text)}</p></div>')
            with st.container(horizontal=True, gap="small", key="hero_ctas"):
                for i, (label, page) in enumerate(ctas):
                    with st.container(key="cta_main" if i == 0 else f"cta_{i}", width="content"):
                        st.page_link(page, label=label)
        with right:
            html_block('<div class="hero-art">' + "".join(f"<span>{a}</span>" for a in art) + "</div>")


def kpis(items: list[tuple[str, str, str]]):
    """(icon, number, caption); the first card is highlighted."""
    cells = "".join(f'<div class="kpi{" hl" if i == 0 else ""}"><div class="ic">{ic}</div><div class="n">{n}</div>'
                    f'<div class="t">{_e(t)}</div></div>' for i, (ic, n, t) in enumerate(items))
    html_block(f'<div class="kpis">{cells}</div>')


# kept for compatibility with older pages
def figures(items: list[tuple[str, str]]):
    kpis([("📊", n, t) for n, t in items])


def note(msg: str, i: str = "⚠️"):
    html_block(f'<div class="note"><span class="i">{i}</span><div>{msg}</div></div>')


def callout(title: str, body_html: str, i: str = "💡"):
    html_block(f'<div class="callout"><div class="ic">{i}</div><div><div class="h">{_e(title)}</div>'
               f'{body_html}</div></div>')


honest = callout


def box_title(title: str, sub: str = "", i: str = ""):
    ic = f'<span class="ic">{i}</span>' if i else ""
    s = f'<div class="box-sub">{_e(sub)}</div>' if sub else ""
    html_block(f'<div class="box-title">{ic}<span class="t">{_e(title)}</span></div>{s}')


panel_title = box_title


def chips(params: dict):
    fmt = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)
    html_block("".join(f'<span class="chip">{_e(k)} <b>{_e(fmt(v))}</b></span>' for k, v in params.items()))


def steps(items: list[tuple[str, str]]):
    li = "".join(f'<li><span class="t">{t}</span><span class="d">{_e(d)}</span></li>' for t, d in items)
    html_block(f'<ol class="flow">{li}</ol>')


def limits(items: list[tuple[str, str, str]]):
    cells = "".join(f'<div class="limit"><span class="i">{i}</span><div><b>{_e(h)}</b><span>{_e(b)}</span></div></div>'
                    for i, h, b in items)
    html_block(f'<div class="limits">{cells}</div>')


def table(df, highlight_first: bool = False):
    """A themed HTML table (st.dataframe draws on a canvas that CSS can't recolour)."""
    def cell(v):
        if isinstance(v, float):
            return f"{v:,.2f}".rstrip("0").rstrip(".") if abs(v) < 10 else f"{v:,.0f}"
        return _e(str(v))
    num = {c for c in df.columns if df[c].dtype.kind in "if"}
    head = "".join(f'<th class="{"r" if c in num else ""}">{_e(str(c))}</th>' for c in df.columns)
    rows = "".join(
        f'<tr class="{"hl" if highlight_first and i == 0 else ""}">' +
        "".join(f'<td class="{"r" if c in num else ""}">{cell(v)}</td>' for c, v in zip(df.columns, r)) + "</tr>"
        for i, r in enumerate(df.itertuples(index=False)))
    html_block(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>')


def footer(author: str, github: str, dataset: str):
    html_block(f'<div class="foot"><span>🚲 Seoul Bike Demand · built by {_e(author)} with scikit-learn & Streamlit</span>'
               f'<span><a href="{github}" target="_blank" rel="noopener">GitHub</a>'
               f'<a href="{dataset}" target="_blank" rel="noopener">Dataset</a></span></div>')


FIELD_ICON = {"temperature": "🌡️", "humidity": "💧", "wind_speed": "🌬️", "visibility": "👁️",
              "dew_point_temperature": "🌫️", "solar_radiation": "☀️", "rainfall": "🌧️", "snowfall": "❄️",
              "hour": "🕒", "date": "📅", "holiday": "🎉"}


def pipeline_flow(model_label: str):
    steps([("Your inputs", "date, hour, weather, holiday"),
           ("Calendar features", "month, weekday, weekend"),
           ("Scale and encode", "fill gaps, scale numbers, one-hot categories"),
           ("Model", model_label),
           ("Undo the log", "back from log scale to bikes"),
           ("Forecast", "bikes per hour, never below zero")])


def aside(msg: str):
    note(msg, i="💡")


def forecast_card(when: str, pred: int, level_text: str, level_css: str, typical: float, kind: str,
                  day_total: int, peak_hour: int, quiet_hour: int):
    diff = pred - typical
    tone = {"level-veryhigh": " veryhigh", "level-low": " low"}.get(level_css, "")
    d = (f'<span class="delta {"up" if diff >= 0 else "down"}">{"▲" if diff >= 0 else "▼"} {abs(diff):,.0f} '
         f'{"more" if diff >= 0 else "fewer"}</span> than a usual {kind} at this time ({typical:,.0f}).')
    html_block(
        f'<div class="forecast-card"><div class="forecast-top{tone}"><span class="when">🕒 {_e(when)}</span>'
        f'<div class="row"><span class="n">{pred:,}</span><span class="u">bikes rented<br>in this hour</span>'
        f'<span class="bike">🚲</span></div><span class="level {level_css}">{_e(level_text)}</span></div>'
        f'<div class="forecast-body"><p class="says">{d}</p>'
        f'<div class="mini"><div><div class="l">Whole day</div><div class="v">{day_total:,}</div></div>'
        f'<div><div class="l">Busiest</div><div class="v">{peak_hour:02d}:00</div></div>'
        f'<div><div class="l">Quietest</div><div class="v">{quiet_hour:02d}:00</div></div></div></div></div>')
