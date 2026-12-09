"""Small styled building blocks (HTML snippets and CSS injection)."""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"


def inject_css():
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text()}</style>", unsafe_allow_html=True)


def lead(title: str, text: str, links: list[tuple[str, str]]):
    a = "".join(f'<a href="{u}" target="_blank" rel="noopener">{html.escape(t)}</a>' for t, u in links)
    st.markdown(f'<div class="lead"><h1>{html.escape(title)}</h1><p>{html.escape(text)}</p>'
                f'<div class="links">{a}</div></div>', unsafe_allow_html=True)


def figures(items: list[tuple[str, str]]):
    """A row of headline numbers, each with a plain-language explanation."""
    cells = "".join(f'<div class="fig"><div class="n">{n}</div><div class="t">{html.escape(t)}</div></div>'
                    for n, t in items)
    st.markdown(f'<div class="figures">{cells}</div>', unsafe_allow_html=True)


def note(msg: str):
    """Amber note for caveats and warnings. `msg` may contain simple HTML."""
    st.markdown(f'<div class="note">{msg}</div>', unsafe_allow_html=True)


def aside(msg: str):
    st.markdown(f'<div class="aside">{msg}</div>', unsafe_allow_html=True)


def panel_title(title: str, sub: str = ""):
    s = f'<div class="panel-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(f'<div class="panel-title">{html.escape(title)}</div>{s}', unsafe_allow_html=True)


def chips(params: dict):
    def fmt(v):
        return f"{v:.3g}" if isinstance(v, float) else str(v)
    st.markdown("".join(f'<span class="chip">{html.escape(k)} <b>{html.escape(fmt(v))}</b></span>'
                        for k, v in params.items()), unsafe_allow_html=True)


def pipeline_flow(model_label: str):
    steps = [("Your inputs", "date, hour, weather, holiday"),
             ("Calendar features", "month, weekday, weekend"),
             ("Scale and encode", "fill gaps, scale numbers, one-hot categories"),
             ("Model", model_label),
             ("Undo the log", "back from log scale to bikes"),
             ("Forecast", "bikes per hour, never below zero")]
    items = "".join(f'<li><span class="t">{t}</span><span class="d">{html.escape(d)}</span></li>' for t, d in steps)
    st.markdown(f'<ol class="flow">{items}</ol>', unsafe_allow_html=True)
