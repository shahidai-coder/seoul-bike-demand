"""Small styled building blocks (HTML cards, badges, CSS injection)."""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"


def inject_css():
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text()}</style>", unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = "", delay: int = 1):
    st.markdown(
        f'<div class="card d{delay}"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-sub">{html.escape(sub)}</div></div>',
        unsafe_allow_html=True)


def warn(msg: str):
    st.markdown(f'<div class="warn-card">⚠️ {msg}</div>', unsafe_allow_html=True)


def info(msg: str):
    st.markdown(f'<div class="info-card">{msg}</div>', unsafe_allow_html=True)


def panel_title(text: str, tag: str | None = None, kind: str = "cv"):
    t = f'<span class="panel-tag tag-{kind}">{html.escape(tag)}</span>' if tag else ""
    st.markdown(f'<div class="panel-title">{html.escape(text)}{t}</div>', unsafe_allow_html=True)


def chips(params: dict):
    def fmt(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    st.markdown("".join(f'<span class="chip">{html.escape(k)} = <b>{html.escape(fmt(v))}</b></span>'
                        for k, v in params.items()), unsafe_allow_html=True)


def hero(title: str, pitch: str, links: list[tuple[str, str]]):
    badges = "".join(f'<a class="badge-link" href="{u}" target="_blank">{html.escape(t)}</a>' for t, u in links)
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(pitch)}</p>{badges}</div>',
                unsafe_allow_html=True)


def pipeline_flow(model_label: str):
    steps = [("Raw input", "date, hour, weather, holiday"),
             ("Time features", "month sin/cos, weekday, weekend"),
             ("Scale / encode", "median-impute + scale · one-hot"),
             ("Model", model_label),
             ("log-inverse", "expm1(log1p prediction)"),
             ("Prediction", "bikes / hour, clipped ≥ 0")]
    parts = []
    for i, (t, d) in enumerate(steps):
        parts.append(f'<div class="flow-step"><div class="t">{t}</div><div class="d">{d}</div></div>')
        if i < len(steps) - 1:
            parts.append('<div class="flow-arrow">→</div>')
    st.markdown(f'<div class="flow">{"".join(parts)}</div>', unsafe_allow_html=True)
