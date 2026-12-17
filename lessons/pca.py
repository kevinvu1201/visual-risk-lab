"""Principal component analysis."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (BLUE, GRAY, GREEN, ORANGE, PALETTE, PURPLE, RED, caveat, header, key_idea, reseed, risk_note,
                    section, setup, show, style)


def _eig(X):
    C = np.cov(X, rowvar=False)
    w, v = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    return w[order], v[:, order]


def pca():
    setup()
    header("Dimension reduction", "Principal component analysis (PCA)",
           "When many variables move together, a few hidden directions often explain most of what is going on. "
           "PCA finds those directions: it rotates the data so the first axis captures as much variation as "
           "possible, the second as much of the rest, and so on.")

    # ---- 1
    section(1, "Looking for the direction of most variation")
    st.markdown("""
Here are daily returns of two related assets. They are correlated, so the cloud is a tilted ellipse. Suppose
you could keep only **one number** per day instead of two. The natural choice is the position of each point
along some line through the centre: its **projection**.

Rotate the line. The dots on the line are the projections and the thin segments show what is lost. The
**variance of the projections** measures how much of the data's spread the line keeps. PCA picks the angle where
it is largest. That angle also makes the lost segments as short as possible, because the two always add up to
the same total.
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        rho = st.slider("Correlation between the assets", -0.95, 0.95, 0.75, 0.05)
        ratio = st.slider("Volatility of asset 2 relative to asset 1", 0.3, 2.0, 1.0, 0.05)
        theta = st.slider("Angle of the line (degrees)", 0, 180, 10)
        seed = reseed("pca_seed", "🎲 New data")
    r = np.random.default_rng(seed)
    z = r.standard_normal((150, 2))
    X = np.column_stack([z[:, 0], ratio * (rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1])])
    X -= X.mean(0)
    w, V = _eig(X)
    total = w.sum()
    th = np.deg2rad(theta)
    u = np.array([np.cos(th), np.sin(th)])
    proj = X @ u
    P = np.outer(proj, u)
    kept = proj.var(ddof=1)
    pc1_angle = np.rad2deg(np.arctan2(V[1, 0], V[0, 0])) % 180
    with c1:
        st.metric("Variance kept along the line", f"{kept:.3f}", help="Total variance " + f"{total:.3f}")
        st.metric("Share of total variance", f"{kept / total:.1%}")
        st.metric("Best angle (PC1)", f"{pc1_angle:.1f}°")
    with c2:
        fig = go.Figure()
        sx, sy = [], []
        for (x0, y0), (x1, y1) in zip(X, P):
            sx += [x0, x1, None]
            sy += [y0, y1, None]
        fig.add_scatter(x=sx, y=sy, mode="lines", line=dict(color="rgba(220,38,38,.45)", width=1),
                        name="Lost information")
        L = 4.5
        fig.add_scatter(x=[-L * u[0], L * u[0]], y=[-L * u[1], L * u[1]], mode="lines",
                        line=dict(color=ORANGE, width=3), name="Your line")
        fig.add_scatter(x=X[:, 0], y=X[:, 1], mode="markers", marker=dict(color=BLUE, size=7, opacity=0.7),
                        name="Daily returns")
        fig.add_scatter(x=P[:, 0], y=P[:, 1], mode="markers", marker=dict(color=ORANGE, size=6),
                        name="Projections")
        style(fig, 460, None, xaxis=dict(range=[-4, 4], title="asset 1 return (standardised)"),
              yaxis=dict(range=[-4, 4], scaleanchor="x", title="asset 2 return"))
        show(fig)
    angles = np.arange(0, 181)
    var_by = [(X @ np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])).var(ddof=1) for a in angles]
    fig = go.Figure()
    fig.add_scatter(x=angles, y=var_by, line=dict(color=PURPLE, width=3), name="Variance kept")
    fig.add_scatter(x=angles, y=total - np.array(var_by), line=dict(color=RED, width=2, dash="dot"),
                    name="Variance lost")
    fig.add_vline(x=theta, line_color=ORANGE, annotation_text="your angle")
    fig.add_vline(x=pc1_angle, line_color=GREEN, line_dash="dash", annotation_text="PC1",
                  annotation_position="bottom right")
    style(fig, 280, "Variance kept vs angle", xaxis_title="angle (degrees)")
    show(fig)

    # ---- 2
    section(2, "Principal components are eigenvectors")
    st.markdown("""
There is no need to search angle by angle. The directions of maximum variance are the **eigenvectors** of the
data's covariance matrix $\\Sigma$, and the variance along each one is its **eigenvalue**:
""")
    st.latex(r"\Sigma v_k = \lambda_k v_k, \qquad \lambda_1 \ge \lambda_2 \ge \dots, \qquad "
             r"\text{share explained by PC}_k = \frac{\lambda_k}{\sum_j \lambda_j}")
    st.markdown("""
The eigenvectors are perpendicular, so PCA is just a **rotation** of the axes. In the new coordinates (the
**scores**), the components are uncorrelated.
""")
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_scatter(x=X[:, 0], y=X[:, 1], mode="markers", marker=dict(color=BLUE, size=6, opacity=0.5),
                        showlegend=False)
        for k, col in ((0, GREEN), (1, PURPLE)):
            vec = V[:, k] * 2 * np.sqrt(w[k])
            fig.add_annotation(x=vec[0], y=vec[1], ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowwidth=4, arrowcolor=col, text="")
            fig.add_annotation(x=vec[0] * 1.15, y=vec[1] * 1.15, text=f"<b>PC{k + 1}</b>", showarrow=False,
                               font=dict(color=col, size=14))
        style(fig, 380, "Original axes, with the principal directions",
              xaxis=dict(range=[-4, 4]), yaxis=dict(range=[-4, 4], scaleanchor="x"))
        show(fig)
    with c2:
        S = X @ V
        fig = go.Figure(go.Scatter(x=S[:, 0], y=S[:, 1], mode="markers",
                                   marker=dict(color=GREEN, size=6, opacity=0.6)))
        style(fig, 380, f"Rotated: PC scores (correlation {np.corrcoef(S.T)[0, 1]:.2f})", showlegend=False,
              xaxis=dict(range=[-4, 4], title="PC1 score"), yaxis=dict(range=[-4, 4], scaleanchor="x",
                                                                      title="PC2 score"))
        show(fig)
    m = st.columns(2)
    m[0].metric("PC1 explains", f"{w[0] / total:.1%}")
    m[1].metric("PC2 explains", f"{w[1] / total:.1%}")
    key_idea("The stronger the correlation, the more PC1 explains and the less you lose by keeping only it. "
             "With zero correlation and equal volatilities there is no preferred direction, so PCA has nothing "
             "to compress.")

    # ---- 3
    section(3, "From three dimensions to two")
    st.markdown("""
The real payoff comes in higher dimensions. These points live in 3-D, but nearly all of their variation lies
in a tilted plane. PCA finds that plane (PC1 and PC2) and the small leftover direction (PC3). Dropping PC3
flattens the cloud onto the plane with very little loss. Drag the 3-D chart to rotate it.
""")
    noise = st.slider("Thickness of the cloud (PC3 noise)", 0.0, 1.5, 0.25, 0.05)
    r = np.random.default_rng(5)
    t = r.standard_normal((300, 2)) * [3.0, 1.4]
    nrm = np.array([1.0, 1.0, 2.0]) / np.sqrt(6)
    e1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    e2 = np.cross(nrm, e1)
    X3 = t[:, :1] * e1 + t[:, 1:] * e2 + r.standard_normal((300, 1)) * noise * nrm
    w3, V3 = _eig(X3)
    S3 = (X3 - X3.mean(0)) @ V3
    fig = go.Figure()
    fig.add_scatter3d(x=X3[:, 0], y=X3[:, 1], z=X3[:, 2], mode="markers",
                      marker=dict(size=3, color=t[:, 0], colorscale="Viridis"))
    g = np.linspace(-7, 7, 2)
    A, B = np.meshgrid(g, g)
    plane = X3.mean(0) + A[..., None] * V3[:, 0] + B[..., None] * V3[:, 1] * 0.6
    fig.add_surface(x=plane[..., 0], y=plane[..., 1], z=plane[..., 2], showscale=False, opacity=0.25,
                    colorscale=[[0, ORANGE], [1, ORANGE]], hoverinfo="skip")
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      scene=dict(aspectmode="data", camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
                                 xaxis_title="x", yaxis_title="y", zaxis_title="z"))
    st.markdown("<div class='ctitle'>The 3-D cloud and the PC1–PC2 plane (drag to rotate)</div>",
                unsafe_allow_html=True)
    show(fig)
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig = go.Figure(go.Scatter(x=S3[:, 0], y=S3[:, 1], mode="markers",
                                   marker=dict(size=5, color=t[:, 0], colorscale="Viridis")))
        style(fig, 300, "Projected onto PC1 and PC2", showlegend=False, xaxis_title="PC1",
              yaxis=dict(scaleanchor="x", title="PC2"))
        show(fig)
    with c2:
        fig = go.Figure(go.Bar(x=["PC1", "PC2", "PC3"], y=w3 / w3.sum(), marker_color=[GREEN, PURPLE, GRAY],
                               text=[f"{v:.1%}" for v in w3 / w3.sum()], textposition="outside"))
        style(fig, 300, "Share of variance", yaxis=dict(tickformat=".0%", range=[0, 1.12]), showlegend=False)
        show(fig)

    # ---- 4
    section(4, "A risk classic: the yield curve has three factors")
    st.markdown("""
Interest rates at ten maturities move every day, so the daily change of the curve is a 10-dimensional
observation. Yet decades of studies find that three components explain almost all of it. Below is two years of
simulated daily curve changes. PCA recovers the three famous shapes from the data alone:

- **PC1 – level**: all maturities move together (parallel shift);
- **PC2 – slope**: short and long ends move in opposite directions (steepening or flattening);
- **PC3 – curvature**: the middle moves against both ends (a 'butterfly').
""")
    mats = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    tau = 2.5
    slope_l = (1 - np.exp(-mats / tau)) / (mats / tau)
    curve_l = slope_l - np.exp(-mats / tau)
    r = np.random.default_rng(21)
    days = 500
    f = r.standard_normal((days, 3)) * [6.0, 4.0, 3.0]
    dY = f[:, :1] + f[:, 1:2] * slope_l + f[:, 2:3] * curve_l + r.standard_normal((days, len(mats))) * 0.8
    wy, Vy = _eig(dY)
    # make signs readable: level positive, slope rising with maturity, curvature humped up
    if Vy[:, 0].sum() < 0:
        Vy[:, 0] *= -1
    if Vy[-1, 1] - Vy[0, 1] < 0:
        Vy[:, 1] *= -1
    if Vy[4, 2] < 0:
        Vy[:, 2] *= -1
    share = wy / wy.sum()
    c1, c2 = st.columns([1.5, 1])
    with c1:
        fig = go.Figure()
        for k, nm in enumerate(["PC1 · level", "PC2 · slope", "PC3 · curvature"]):
            fig.add_scatter(x=mats, y=Vy[:, k], name=f"{nm} ({share[k]:.1%})", mode="lines+markers",
                            line=dict(color=PALETTE[[1, 0, 2][k]], width=3))
        fig.add_hline(y=0, line_color=GRAY, line_width=1)
        style(fig, 380, "Loadings: how each maturity responds to each component",
              xaxis=dict(type="log", title="maturity (years)", tickvals=mats, ticktext=[str(m) for m in mats]))
        show(fig)
    with c2:
        fig = go.Figure(go.Bar(x=[f"PC{k + 1}" for k in range(6)], y=share[:6], marker_color=BLUE))
        fig.add_scatter(x=[f"PC{k + 1}" for k in range(6)], y=np.cumsum(share[:6]), mode="lines+markers",
                        line=dict(color=ORANGE), name="cumulative")
        style(fig, 380, "Scree plot", yaxis=dict(tickformat=".0%", range=[0, 1.05]), showlegend=False)
        show(fig)
    st.markdown("**Rebuild a day's curve move from only a few components.**")
    c1, c2 = st.columns([1, 2])
    with c1:
        day = st.slider("Day", 0, days - 1, 37)
        k = st.slider("Components used", 1, 10, 3)
    mu = dY.mean(0)
    sc = (dY[day] - mu) @ Vy[:, :k]
    rec = mu + Vy[:, :k] @ sc
    err = np.sqrt(np.mean((dY[day] - rec) ** 2))
    with c1:
        st.metric("Reconstruction error (RMS, bp)", f"{err:.2f}")
    with c2:
        fig = go.Figure()
        fig.add_scatter(x=mats, y=dY[day], mode="lines+markers", name="Actual change", line=dict(color=BLUE, width=3))
        fig.add_scatter(x=mats, y=rec, mode="lines+markers", name=f"Using {k} component(s)",
                        line=dict(color=ORANGE, width=3, dash="dash"))
        style(fig, 320, None, xaxis=dict(type="log", title="maturity (years)", tickvals=mats,
                                         ticktext=[str(m) for m in mats]), yaxis_title="change (bp)")
        show(fig)
    risk_note("PCA is how market-risk teams reduce hundreds of correlated risk factors to a handful: yield-curve "
              "scenarios for interest-rate risk in the banking book, stress scenarios, and factor models for "
              "portfolio credit risk, where many obligors' asset returns are driven by a few systematic "
              "factors.")
    caveat("PCA follows variance, so variables measured on bigger scales dominate. If your variables have "
           "different units (ratios, amounts, counts), standardise them first. And PCA only captures linear "
           "structure: components are directions of variance, not necessarily meaningful or causal factors.")
