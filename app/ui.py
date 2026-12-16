"""Styling helpers for the Sightline demo (kept apart from app logic)."""

from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
:root { --ink:#111827; --muted:#4B5563; --line:#E5E7EB; --panel:#F8FAFC; --accent:#2563EB; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.01em; }
[data-testid="stHeaderActionElements"] { display:none; }
.stDownloadButton button p { white-space:nowrap; }
.sl-hero { display:flex; align-items:flex-end; justify-content:space-between; gap:1rem;
  flex-wrap:wrap; border-bottom:1px solid var(--line); padding-bottom:.9rem; margin-bottom:1.1rem; }
.sl-hero h1 { font-size:1.75rem; margin:0; line-height:1.15; }
.sl-hero p { color:var(--muted); margin:.25rem 0 0 0; font-size:.98rem; max-width:62ch; }
.sl-badges { display:flex; gap:.4rem; flex-wrap:wrap; }
.sl-badge { border:1px solid var(--line); background:#fff; color:var(--muted); border-radius:999px;
  padding:.15rem .6rem; font-size:.78rem; white-space:nowrap; }
.sl-kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(76px, 1fr)); gap:.5rem;
  margin:.2rem 0 .9rem 0; }
.sl-kpi { border:1px solid var(--line); border-radius:10px; padding:.55rem .65rem; background:#fff; }
.sl-kpi .v { font-size:1.3rem; font-weight:650; color:var(--ink); font-variant-numeric:tabular-nums;
  line-height:1.2; }
.sl-kpi .l { font-size:.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
.sl-chips { display:flex; flex-wrap:wrap; gap:.35rem; margin:.1rem 0 .8rem 0; }
.sl-chip { display:inline-flex; align-items:center; gap:.4rem; border:1px solid var(--line);
  border-radius:999px; padding:.18rem .6rem .18rem .45rem; font-size:.85rem; background:#fff; }
.sl-chip i { width:.7rem; height:.7rem; border-radius:3px; display:inline-block; }
.sl-chip b { font-variant-numeric:tabular-nums; }
.sl-note { color:var(--muted); font-size:.88rem; }
.sl-empty { border:1px dashed #CBD5E1; border-radius:12px; padding:2.2rem 1.4rem; text-align:center;
  color:var(--muted); background:var(--panel); }
.sl-timing { display:flex; height:10px; border-radius:6px; overflow:hidden; margin:.35rem 0 .25rem 0;
  border:1px solid var(--line); }
.sl-timing span { display:block; height:100%; }
.sl-legend { display:flex; gap:.9rem; flex-wrap:wrap; font-size:.8rem; color:var(--muted); }
.sl-legend i { width:.65rem; height:.65rem; border-radius:2px; display:inline-block; margin-right:.3rem;
  vertical-align:-1px; }
[data-testid="stSidebar"] .sl-side-h { font-size:.78rem; text-transform:uppercase; letter-spacing:.05em;
  color:var(--muted); margin:.6rem 0 .1rem 0; font-weight:600; }
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, badges: list[str]) -> None:
    b = "".join(f'<span class="sl-badge">{html.escape(x)}</span>' for x in badges)
    st.markdown(
        f'<div class="sl-hero"><div><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>'
        f'<div class="sl-badges">{b}</div></div>',
        unsafe_allow_html=True,
    )


def kpis(items: list[tuple[str, str]]) -> None:
    cells = "".join(
        f'<div class="sl-kpi"><div class="v">{html.escape(v)}</div><div class="l">{html.escape(k)}</div></div>'
        for k, v in items
    )
    st.markdown(f'<div class="sl-kpis">{cells}</div>', unsafe_allow_html=True)


def chips(counts: dict[str, int], colours: dict[str, str]) -> None:
    if not counts:
        return
    cells = "".join(
        f'<span class="sl-chip"><i style="background:{colours[k]}"></i>{html.escape(k)} <b>{n}</b></span>'
        for k, n in counts.items()
    )
    st.markdown(f'<div class="sl-chips">{cells}</div>', unsafe_allow_html=True)


TIMING_COLOURS = {"preprocess": "#93C5FD", "inference": "#2563EB", "postprocess": "#F59F00"}
TIMING_NAMES = {"preprocess": "Prepare", "inference": "Model", "postprocess": "Decode"}


def _ms(v: float) -> str:
    return f"{v:.1f} ms" if v < 10 else f"{v:.0f} ms"


def timing_bar(t: dict[str, float]) -> None:
    total = max(t.get("total", 0.0), 1e-6)
    parts = "".join(
        f'<span style="width:{100 * t[k] / total:.1f}%;background:{c}" title="{k} {t[k]:.1f} ms"></span>'
        for k, c in TIMING_COLOURS.items()
    )
    legend = "".join(
        f'<span><i style="background:{c}"></i>{TIMING_NAMES[k]} {_ms(t[k])}</span>'
        for k, c in TIMING_COLOURS.items()
    )
    st.markdown(
        f'<div class="sl-timing">{parts}</div><div class="sl-legend">{legend}</div>',
        unsafe_allow_html=True,
    )


def empty(text: str) -> None:
    st.markdown(f'<div class="sl-empty">{html.escape(text)}</div>', unsafe_allow_html=True)


def side_heading(text: str) -> None:
    st.sidebar.markdown(f'<div class="sl-side-h">{html.escape(text)}</div>', unsafe_allow_html=True)
