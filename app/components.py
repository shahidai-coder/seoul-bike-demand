"""Small HTML building blocks and CSS injection."""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"

_e = html.escape


def html_block(s: str):
    st.markdown(s, unsafe_allow_html=True)


def inject_css():
    if CSS_PATH.exists():
        html_block(f"<style>{CSS_PATH.read_text()}</style>")


def page_head(eyebrow: str, title: str, text: str = ""):
    p = f"<p>{text}</p>" if text else ""
    html_block(f'<div class="page-head"><div class="eyebrow">{_e(eyebrow)}</div><h1>{_e(title)}</h1>{p}</div>')


def section(title: str, sub: str = "", num: str = ""):
    s = f'<div class="sub">{sub}</div>' if sub else ""
    n = f'<div class="num">{_e(num)}</div>' if num else ""
    html_block(f'<div class="sec"><div><h2>{_e(title)}</h2>{s}</div>{n}</div>')


def hero(kicker: str, title_html: str, text: str, ctas: list[tuple[str, str, bool]], art: list[str]):
    btns = "".join(f'<a class="btn {"primary" if primary else "ghost"}" href="{u}" target="_self">{_e(t)}</a>'
                   for t, u, primary in ctas)
    tiles = "".join(f"<span>{a}</span>" for a in art)
    html_block(f'<div class="hero"><div><div class="kicker">{_e(kicker)}</div><h1>{title_html}</h1>'
               f'<p>{_e(text)}</p><div class="cta">{btns}</div></div><div class="hero-art">{tiles}</div></div>')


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
