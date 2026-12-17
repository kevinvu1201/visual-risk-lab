"""Shared styling and helpers used by every lesson."""
import plotly.colors as pc
import plotly.graph_objects as go
import streamlit as st

BLUE = "#3b82f6"
ORANGE = "#f97316"
GREEN = "#16a34a"
RED = "#dc2626"
PURPLE = "#8b5cf6"
TEAL = "#0d9488"
GRAY = "#94a3b8"
YELLOW = "#eab308"
PALETTE = [BLUE, ORANGE, GREEN, PURPLE, RED, TEAL, YELLOW, GRAY]

_CSS = """
<style>
.block-container {max-width: 1150px; padding-top: 2.2rem;}
.kicker {text-transform: uppercase; letter-spacing: .12em; font-size: .78rem; font-weight: 600;
         color: #3b82f6; margin-bottom: -0.6rem;}
.lede {font-size: 1.15rem; line-height: 1.6; opacity: .85; max-width: 48rem;}
.sec {display: flex; align-items: center; gap: .7rem; font-size: 1.55rem; font-weight: 700;
      margin: 2.4rem 0 .6rem; padding-top: 1.4rem; border-top: 1px solid rgba(148,163,184,.35);}
.secnum {display: inline-flex; align-items: center; justify-content: center; width: 2rem; height: 2rem;
         border-radius: 50%; background: #3b82f6; color: white; font-size: 1rem; flex-shrink: 0;}
.box {padding: .85rem 1.1rem; border-radius: 6px; margin: .9rem 0 1.1rem; line-height: 1.55;}
.box b.lbl {display: block; font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; margin-bottom: .25rem;}
.key {border-left: 4px solid #3b82f6; background: rgba(59,130,246,.08);}
.key b.lbl {color: #3b82f6;}
.risk {border-left: 4px solid #f97316; background: rgba(249,115,22,.08);}
.risk b.lbl {color: #f97316;}
.warn {border-left: 4px solid #8b5cf6; background: rgba(139,92,246,.08);}
.warn b.lbl {color: #8b5cf6;}
.flips {font-family: ui-monospace, Consolas, monospace; letter-spacing: .15em; word-break: break-all; opacity: .8;}
</style>
"""


def setup():
    st.markdown(_CSS, unsafe_allow_html=True)


def header(kicker, title, lede):
    st.markdown(f"<div class='kicker'>{kicker}</div>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<p class='lede'>{lede}</p>", unsafe_allow_html=True)


def section(num, title):
    st.markdown(f"<div class='sec'><span class='secnum'>{num}</span>{title}</div>", unsafe_allow_html=True)


def _box(cls, label, html):
    st.markdown(f"<div class='box {cls}'><b class='lbl'>{label}</b>{html}</div>", unsafe_allow_html=True)


def key_idea(html):
    _box("key", "Key idea", html)


def risk_note(html):
    _box("risk", "In credit risk", html)


def caveat(html):
    _box("warn", "Watch out", html)


def style(fig, height=380, title=None, **kw):
    layout = dict(
        height=height,
        margin=dict(l=10, r=10, t=55 if title else 30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    layout.update(kw)
    if title:
        layout["title"] = dict(text=title, x=0, font=dict(size=15))
    fig.update_layout(**layout)
    return fig


def show(fig, key=None):
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=key)


def reseed(key, label="🎲 New random sample"):
    """A button that bumps a counter in session state; use the counter as a random seed."""
    if key not in st.session_state:
        st.session_state[key] = 0
    if st.button(label, key=key + "_btn"):
        st.session_state[key] += 1
    return st.session_state[key]


def blend(frac, lo="#dbeafe", hi="#fed7aa"):
    """Colour between blue-ish (0) and orange-ish (1)."""
    return pc.sample_colorscale([[0, lo], [1, hi]], [float(frac)])[0]


def two_class_scatter(fig, X, y, names=("Repaid", "Defaulted"), size=7, opacity=0.85, showlegend=True):
    for cls, col, sym in [(0, BLUE, "circle"), (1, ORANGE, "x")]:
        m = y == cls
        fig.add_trace(go.Scatter(
            x=X[m, 0], y=X[m, 1], mode="markers", name=names[cls], showlegend=showlegend,
            marker=dict(color=col, size=size, symbol=sym, opacity=opacity,
                        line=dict(width=0.6, color="white") if sym == "circle" else dict(width=1.5, color=col)),
        ))
    return fig
