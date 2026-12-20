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
    # Ink neutrals that stay grey; the one colour is the Ddareungi green, used rarely.
    "dark": {
        "paper": "#121315", "card": "#17181B", "tint": "#1F2124", "raised-hover": "#26282C",
        "line": "rgba(236,237,239,.08)", "line-2": "rgba(236,237,239,.16)",
        "ink": "#ECEDEF", "ink-soft": "#A6A9B0", "muted": "#868A92",
        "accent": "#3FBF7F", "accent-ink": "#4FCB8C", "accent-tint": "rgba(63,191,127,.12)", "on-accent": "#07140D",
        "primary-btn": "#ECEDEF", "primary-btn-hover": "#FFFFFF", "on-primary": "#121315",
        "warn-ink": "#D9A648", "warn-tint": "rgba(217,166,72,.07)", "warn-line": "rgba(217,166,72,.24)",
        "bar": "#2C2F34", "bar-strong": "#5B5F66", "header-bg": "#121315", "float": "none",
    },
    "light": {
        "paper": "#F7F7F8", "card": "#FFFFFF", "tint": "#F1F2F4", "raised-hover": "#E8E9EC",
        "line": "rgba(23,24,27,.08)", "line-2": "rgba(23,24,27,.16)",
        "ink": "#17181B", "ink-soft": "#4D5159", "muted": "#6B6F78",
        "accent": "#15803D", "accent-ink": "#15803D", "accent-tint": "#E9F6EE", "on-accent": "#FFFFFF",
        "primary-btn": "#17181B", "primary-btn-hover": "#2A2C30", "on-primary": "#FFFFFF",
        "warn-ink": "#A16207", "warn-tint": "#FDF8EC", "warn-line": "#F0DFB4",
        "bar": "#DCDEE2", "bar-strong": "#9A9EA6", "header-bg": "#FFFFFF", "float": "0 8px 24px rgba(0,0,0,.06)",
    },
}
FONT_VARS = ('--body: "Public Sans", system-ui, -apple-system, "Segoe UI", sans-serif; '
             '--mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;')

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
[data-testid="stCheckbox"] label[data-selected] > div:not([data-testid]) { background-color: var(--accent) !important; }
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div { background-color: var(--tint) !important; border-color: var(--line) !important; }
[data-baseweb="input"] input, [data-baseweb="base-input"] input { color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important; }
[data-baseweb="popover"] > div, [data-baseweb="calendar"], [data-baseweb="menu"], [data-baseweb="calendar"] > div { background-color: var(--card) !important; color: var(--ink) !important; }
[data-baseweb="calendar"] * { color: var(--ink); }
[data-baseweb="calendar"] [aria-selected="true"] div { color: var(--on-accent) !important; }
[data-baseweb="calendar"] button svg, [data-baseweb="calendar"] svg { fill: var(--ink) !important; color: var(--ink) !important; }
[data-testid="stSliderThumbValue"] { color: var(--ink) !important; }
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color: var(--muted) !important; }
[data-baseweb="slider"] [role="slider"] { background-color: var(--accent) !important; box-shadow: none !important; }
[data-baseweb="checkbox"] > div:first-child, [data-baseweb="checkbox"] [role="switch"] + div { background-color: var(--line-2) !important; }
[data-baseweb="checkbox"] input:checked + div, [data-baseweb="checkbox"] input:checked ~ div:first-child { background-color: var(--accent) !important; }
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
  background-color: var(--accent-tint) !important; color: var(--accent-ink) !important; border-color: var(--accent) !important; }
[data-testid="stButtonGroup"] button p { color: inherit !important; }
.stButton > button p { color: inherit !important; }
[data-testid="stMarkdownContainer"] code { background: var(--tint) !important; color: var(--ink) !important; }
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


def _title_key(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def page_head(eyebrow: str, title: str, text: str = ""):
    p = f"<p>{text}</p>" if text else ""
    eb = "" if _title_key(eyebrow) == _title_key(title) else f'<div class="eyebrow">{_e(eyebrow)}</div>'
    html_block(f'<div class="page-head">{eb}<h1>{_e(title)}</h1>{p}</div>')


def _short(s: str) -> str:
    """Captions of one sentence end without a period."""
    return s[:-1] if s.endswith(".") and ". " not in s else s


def section(title: str, sub: str = "", num: str = ""):
    s = f'<div class="sub">{_short(sub)}</div>' if sub else ""
    n = f'<div class="num">{_e(num)}</div>' if num else ""
    html_block(f'<div class="sec"><div><h2>{_e(title)}</h2>{s}</div>{n}</div>')


def hour_stamp(hour: int, on: bool = False) -> str:
    """The signature: an hour set like a transit board, e.g. 08:00."""
    return f'<span class="hr{" on" if on else ""}">{int(hour):02d}:00</span>'


def hero(title: str, text: str, ctas: list[tuple[str, object, str]], preview_html: str):
    """Text on the left, a live forecast on the right. Buttons are st.page_link, so they switch pages without a reload."""
    with st.container(key="hero"):
        left, right = st.columns([1, 1], gap="large", vertical_alignment="center")
        with left:
            html_block(f'<div class="hero-text"><h1>{_e(title)}</h1><p>{_e(text)}</p></div>')
            with st.container(horizontal=True, gap="small", key="hero_ctas"):
                for i, (label, page, icon) in enumerate(ctas[:2]):
                    with st.container(key="cta_main" if i == 0 else f"cta_{i}", width="content"):
                        st.page_link(page, label=label, icon=icon)
        with right:
            html_block(preview_html)


def forecast_preview(when: str, cond: str, hour: int, pred: int, day: list[int]) -> str:
    """A small live readout for the hero: the number and the 24 hours around it."""
    top = max(max(day), 1)
    bars = "".join(f'<i class="{"on" if h == hour else ""}" style="height:{max(v / top * 100, 2):.1f}%"></i>'
                   for h, v in enumerate(day))
    axis = "".join(f"<span>{h:02d}</span>" for h in (0, 6, 12, 18))
    return (f'<div class="preview"><div class="top"><span class="when">{_e(when)}</span>{hour_stamp(hour, on=True)}</div>'
            f'<div class="cond">{_e(cond)}</div>'
            f'<div class="n">{pred:,}</div><div class="u">bikes rented in that hour</div>'
            f'<div class="strip">{bars}</div><div class="strip-axis">{axis}</div>'
            f'<div class="foot-note">Forecast live by the model each time the page loads, with that weather held for the whole day</div></div>')


def kpis(items: list[tuple[str, str]]):
    """(figure, caption); the first figure carries the accent."""
    cells = "".join(f'<div class="kpi{" hl" if i == 0 else ""}"><div class="n">{n}</div><div class="t">{_e(t)}</div></div>'
                    for i, (n, t) in enumerate(items))
    html_block(f'<div class="kpis">{cells}</div>')


# kept for compatibility with older pages
def figures(items: list[tuple[str, str]]):
    kpis(items)


# lucide icons, 16px, stroke 1.5
_ALERT = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" '
          'stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
          '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>')
_INFO = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" '
         'stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>')


def note(msg: str, kind: str = "warn"):
    icon = _INFO if kind == "info" else _ALERT
    html_block(f'<div class="note{" info" if kind == "info" else ""}">{icon}<div>{msg}</div></div>')


def callout(title: str, body_html: str):
    note(f"<b>{_e(title)}</b> {body_html}", kind="info")


honest = callout


def box_title(title: str, sub: str = ""):
    s = f'<div class="box-sub">{_e(_short(sub))}</div>' if sub else ""
    html_block(f'<div class="box-title"><span class="t">{_e(title)}</span></div>{s}')


panel_title = box_title


def chips(params: dict):
    fmt = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)
    html_block('<div class="chips">' + "".join(f'<span class="chip">{_e(k)} <b>{_e(fmt(v))}</b></span>'
                                              for k, v in params.items()) + "</div>")


def steps(items: list[tuple[str, str]]):
    li = "".join(f'<li><span class="t">{t}</span><span class="d">{_e(d)}</span></li>' for t, d in items)
    html_block(f'<ol class="flow">{li}</ol>')


def limits(items: list[tuple[str, str]]):
    cells = "".join(f'<div class="limit"><b>{_e(h)}</b><span>{_e(b)}</span></div>' for h, b in items)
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
    html_block(f'<div class="foot"><span>Seoul Bike Demand, built by {_e(author)} with scikit-learn and Streamlit</span>'
               f'<span><a href="{github}" target="_blank" rel="noopener">GitHub</a>'
               f'<a href="{dataset}" target="_blank" rel="noopener">Dataset</a></span></div>')


def pipeline_flow(model_label: str):
    steps([("Your inputs", "date, hour, weather, holiday"),
           ("Calendar features", "month, weekday, weekend"),
           ("Scale and encode", "fill gaps, scale numbers, one-hot categories"),
           ("Model", model_label),
           ("Undo the log", "back from log scale to bikes"),
           ("Forecast", "bikes per hour, never below zero")])


def aside(msg: str):
    note(msg, kind="info")


def forecast_card(when: str, hour: int, pred: int, level_text: str, level_css: str, typical: float, kind: str,
                  day_total: int, peak_hour: int, quiet_hour: int):
    diff = pred - typical
    d = (f'<span class="delta {"up" if diff >= 0 else "down"}">{"+" if diff >= 0 else "−"}{abs(diff):,.0f}</span> '
         f'vs a usual {kind} at this hour ({typical:,.0f})')
    html_block(
        f'<div class="forecast-card"><div class="forecast-top"><div class="when">{hour_stamp(hour, on=True)}'
        f'<span>{_e(when)}</span></div>'
        f'<div class="row"><span class="n">{pred:,}</span><span class="u">bikes rented<br>in this hour</span></div>'
        f'<span class="level {level_css}">{_e(level_text)}</span></div>'
        f'<div class="forecast-body"><p class="says">{d}</p>'
        f'<div class="mini"><div><div class="l">Whole day</div><div class="v">{day_total:,}</div></div>'
        f'<div><div class="l">Busiest</div><div class="v">{peak_hour:02d}:00</div></div>'
        f'<div><div class="l">Quietest</div><div class="v">{quiet_hour:02d}:00</div></div></div></div></div>')
