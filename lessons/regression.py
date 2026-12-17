"""Linear regression and correlation."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from common import (BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, caveat, header, key_idea, reseed, risk_note, section,
                    setup, show, style)


def _data(n, noise, seed):
    r = np.random.default_rng(seed)
    x = r.uniform(-4, 6, n)  # GDP growth, %
    y = 4.0 - 0.45 * x + r.normal(0, noise, n)  # default rate, %
    return x, y


def _ols(x, y):
    b1 = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    return y.mean() - b1 * x.mean(), b1


def linear():
    setup()
    header("Regression · Lesson 1", "Linear regression",
           "Regression finds the straight line that best explains one variable using another. Here: how a "
           "portfolio's yearly default rate moves with GDP growth. First fit the line by hand, then see how "
           "least squares does it for you.")
    st.markdown("""
A simple linear regression models the outcome $y$ as a straight line in the predictor $x$ plus noise:
""")
    st.latex(r"y_i = \beta_0 + \beta_1 x_i + \varepsilon_i")
    st.markdown("""
$\\beta_0$ is the **intercept** (the predicted $y$ when $x = 0$) and $\\beta_1$ is the **slope** (how much $y$
changes when $x$ rises by one unit). For any candidate line, the **residual** $e_i = y_i - \\hat y_i$ is the
vertical gap between a point and the line. **Ordinary least squares (OLS)** picks the line that makes the sum
of squared residuals (SSE) as small as possible.
""")
    c = st.columns([1, 1, 1])
    n = c[0].slider("Number of years (points)", 10, 200, 40, 5)
    noise = c[1].slider("Noise level", 0.1, 3.0, 0.8, 0.1)
    with c[2]:
        st.write("")
        seed = reseed("reg_seed", "🎲 New data")
    x, y = _data(n, noise, seed)
    b0_hat, b1_hat = _ols(x, y)
    sse_hat = ((y - b0_hat - b1_hat * x) ** 2).sum()

    section(1, "Fit the line yourself")
    c1, c2 = st.columns([1, 2.4])
    with c1:
        b0 = st.slider("Intercept β₀", -2.0, 10.0, 2.0, 0.05)
        b1 = st.slider("Slope β₁", -2.0, 1.0, 0.0, 0.01)
        show_ols = st.checkbox("Reveal the OLS line", False)
        show_sq = st.checkbox("Draw squared residuals", False)
        sse = ((y - b0 - b1 * x) ** 2).sum()
        st.metric("Your SSE", f"{sse:.1f}", delta=f"{sse - sse_hat:+.1f} vs best", delta_color="inverse")
        st.metric("Best possible SSE (OLS)", f"{sse_hat:.1f}")
    with c2:
        fig = go.Figure()
        yhat = b0 + b1 * x
        if show_sq:
            for xi, yi, fi in zip(x, y, yhat):
                side = yi - fi
                fig.add_shape(type="rect", x0=xi, x1=xi + abs(side) * (1 if xi < 1 else -1), y0=fi, y1=yi,
                              fillcolor="rgba(239,68,68,.12)", line=dict(color="rgba(239,68,68,.4)", width=1))
        rx, ry = [], []
        for xi, yi, fi in zip(x, y, yhat):
            rx += [xi, xi, None]
            ry += [yi, fi, None]
        fig.add_scatter(x=rx, y=ry, mode="lines", line=dict(color=RED, width=1.5), name="Residuals")
        fig.add_scatter(x=x, y=y, mode="markers", marker=dict(color=BLUE, size=8), name="Observed year")
        xs = np.array([-4.5, 6.5])
        fig.add_scatter(x=xs, y=b0 + b1 * xs, line=dict(color=ORANGE, width=3), name="Your line")
        if show_ols:
            fig.add_scatter(x=xs, y=b0_hat + b1_hat * xs, line=dict(color=GREEN, width=3, dash="dash"),
                            name=f"OLS: ŷ = {b0_hat:.2f} {b1_hat:+.2f}x")
        style(fig, 430, None, xaxis_title="GDP growth (%)", yaxis_title="Default rate (%)",
              yaxis=dict(scaleanchor="x", scaleratio=1) if show_sq else {})
        show(fig)
    key_idea("Squaring the residuals means big misses cost a lot more than small ones, and it makes the best "
             "line unique and easy to compute. Tick 'Draw squared residuals' to see the SSE literally as area.")

    section(2, "The error landscape")
    st.markdown("""
Every pair $(\\beta_0, \\beta_1)$ gives an SSE, so the SSE is a surface over the plane of parameters. The
contours below are that surface seen from above. It is a smooth bowl with a single lowest point: the OLS
solution. Your current line is the orange dot; moving the sliders above walks you around the bowl.
""")
    g0 = np.linspace(-2, 10, 120)
    g1 = np.linspace(-2, 1, 120)
    B0, B1 = np.meshgrid(g0, g1)
    Z = ((y[None, None, :] - B0[..., None] - B1[..., None] * x[None, None, :]) ** 2).sum(-1)
    fig = go.Figure(go.Contour(x=g0, y=g1, z=np.log10(Z), colorscale="Blues_r", showscale=False,
                               contours=dict(coloring="heatmap"), hovertemplate="β₀=%{x:.2f}<br>β₁=%{y:.2f}"
                               "<extra></extra>", ncontours=25))
    fig.add_scatter(x=[b0_hat], y=[b1_hat], mode="markers", marker=dict(symbol="star", size=16, color=GREEN),
                    name="OLS minimum")
    fig.add_scatter(x=[b0], y=[b1], mode="markers", marker=dict(size=13, color=ORANGE,
                                                                 line=dict(color="white", width=2)),
                    name="Your line")
    style(fig, 380, "log₁₀(SSE) over (β₀, β₁)", xaxis_title="intercept β₀", yaxis_title="slope β₁")
    show(fig)

    section(3, "The least-squares solution")
    st.markdown("Setting the derivatives of the SSE to zero gives a closed-form answer:")
    st.latex(r"\hat\beta_1 = \frac{\sum (x_i-\bar x)(y_i-\bar y)}{\sum (x_i-\bar x)^2} = "
             r"\frac{\operatorname{cov}(x,y)}{\operatorname{var}(x)}, \qquad \hat\beta_0 = \bar y - \hat\beta_1 \bar x")
    tss = ((y - y.mean()) ** 2).sum()
    ess = tss - sse_hat
    r2 = ess / tss
    st.markdown(f"""
Here $\\hat\\beta_1 = {b1_hat:.3f}$: each extra percentage point of GDP growth goes with a default rate about
**{abs(b1_hat):.2f} points {'lower' if b1_hat < 0 else 'higher'}**.

How good is the fit? Split the total variation of $y$ around its mean (TSS) into the part the line explains
(ESS) and the part left over (SSE). The share explained is **R²**.
""")
    c1, c2 = st.columns([1.4, 1])
    with c1:
        fig = go.Figure()
        fig.add_bar(y=["Total (TSS)"], x=[tss], orientation="h", marker_color=GRAY, name="TSS")
        fig.add_bar(y=["Split"], x=[ess], orientation="h", marker_color=BLUE, name="Explained (ESS)")
        fig.add_bar(y=["Split"], x=[sse_hat], orientation="h", marker_color=RED, name="Unexplained (SSE)")
        style(fig, 220, None, barmode="stack")
        show(fig)
    with c2:
        st.latex(r"R^2 = \frac{\text{ESS}}{\text{TSS}} = 1 - \frac{\text{SSE}}{\text{TSS}}")
        st.metric("R²", f"{r2:.3f}")
        st.caption("Turn up the noise level and R² falls: the same trend, but less of the variation is explained.")

    section(4, "Correlation")
    st.markdown("""
The **correlation coefficient** $r$ measures how tightly points cluster around a straight line, from −1
(perfect downward line) through 0 (no linear relation) to +1. In simple regression $R^2 = r^2$, and the slope
is $\\hat\\beta_1 = r\\,s_y/s_x$.
""")
    c1, c2 = st.columns([1, 2.4])
    with c1:
        rho = st.slider("Correlation r", -1.0, 1.0, 0.6, 0.05)
        seed2 = reseed("corr_seed", "🎲 New sample")
    r = np.random.default_rng(seed2)
    z1, z2 = r.standard_normal((2, 400))
    xa, ya = z1, rho * z1 + np.sqrt(max(1 - rho ** 2, 0)) * z2
    with c1:
        st.metric("Sample correlation", f"{np.corrcoef(xa, ya)[0, 1]:.3f}")
    with c2:
        fig = go.Figure(go.Scatter(x=xa, y=ya, mode="markers", marker=dict(color=PURPLE, size=6, opacity=0.6)))
        a0, a1 = _ols(xa, ya)
        fig.add_scatter(x=[-3.5, 3.5], y=[a0 - 3.5 * a1, a0 + 3.5 * a1], line=dict(color=ORANGE, width=3))
        style(fig, 380, None, showlegend=False, xaxis=dict(range=[-3.8, 3.8]),
              yaxis=dict(range=[-3.8, 3.8], scaleanchor="x"))
        show(fig)
    caveat("Correlation only captures <i>linear</i> association, and it says nothing about causation. A strong "
           "correlation between GDP and defaults does not tell you which drives which, or whether a third "
           "factor drives both.")

    section(5, "Outliers and leverage")
    st.markdown("""
Because errors are squared, a single extreme point can drag the whole line towards it. Points far out on the
$x$ axis have the most **leverage**. Move the extra point (a crisis year) and compare the fit with and
without it.
""")
    c1, c2 = st.columns([1, 2.4])
    with c1:
        ox = st.slider("Crisis year: GDP growth (%)", -10.0, 6.0, -8.0, 0.5)
        oy = st.slider("Crisis year: default rate (%)", 0.0, 20.0, 15.0, 0.5)
    xo, yo = np.r_[x, ox], np.r_[y, oy]
    c0, c1_ = _ols(xo, yo)
    with c1:
        st.metric("Slope without the point", f"{b1_hat:.3f}")
        st.metric("Slope with the point", f"{c1_:.3f}", delta=f"{c1_ - b1_hat:+.3f}")
    with c2:
        fig = go.Figure()
        fig.add_scatter(x=x, y=y, mode="markers", marker=dict(color=BLUE, size=7), name="Normal years")
        fig.add_scatter(x=[ox], y=[oy], mode="markers", marker=dict(color=RED, size=15, symbol="diamond"),
                        name="Crisis year")
        xs = np.array([-10.5, 6.5])
        fig.add_scatter(x=xs, y=b0_hat + b1_hat * xs, line=dict(color=GREEN, dash="dash"), name="Fit without")
        fig.add_scatter(x=xs, y=c0 + c1_ * xs, line=dict(color=ORANGE, width=3), name="Fit with")
        style(fig, 400, None, xaxis_title="GDP growth (%)", yaxis_title="Default rate (%)")
        show(fig)
    risk_note("Regressions of default rates on macro variables are the core of stress-testing and of the "
              "forward-looking adjustments in IFRS 9. They are usually run on the <i>probit or logit</i> of the "
              "default rate so predictions stay between 0 and 1, and a handful of crisis years carry most of the "
              "information, so leverage matters a great deal.")
