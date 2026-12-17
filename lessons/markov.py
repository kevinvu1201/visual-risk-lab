"""Markov chains, and their use for credit-rating migration."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import (BLUE, GRAY, GREEN, ORANGE, PALETTE, PURPLE, RED, caveat, header, key_idea, reseed, risk_note,
                    section, setup, show, style)


def simulate(P, start, steps, seed):
    r = np.random.default_rng(seed)
    cum = np.cumsum(P, axis=1)
    s = [start]
    u = r.random(steps)
    n = len(P)
    for k in range(steps):
        s.append(min(int(np.searchsorted(cum[s[-1]], u[k])), n - 1))
    return np.array(s)


def stationary(P):
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


def chain_figure(P, labels, colors, path=None, height=400, speed=600):
    """State diagram with arrows proportional to transition probabilities, plus an optional animated walker."""
    n = len(labels)
    if n == 2:
        pos = np.array([[-1.0, 0.0], [1.0, 0.0]])
    else:
        ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
        pos = np.column_stack([np.cos(ang), np.sin(ang)]) * 1.1
    R = 0.32
    fig = go.Figure()
    for i in range(n):
        for j in range(n):
            if i == j or P[i, j] < 0.005:
                continue
            a, b = pos[i], pos[j]
            u = (b - a) / np.linalg.norm(b - a)
            perp = np.array([-u[1], u[0]])
            s = a + u * R + perp * 0.09
            e = b - u * R + perp * 0.09
            fig.add_annotation(x=e[0], y=e[1], ax=s[0], ay=s[1], xref="x", yref="y", axref="x", ayref="y",
                               showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1 + 5 * P[i, j],
                               arrowcolor=colors[i], opacity=0.75, text="")
            mid = (s + e) / 2 + perp * 0.13
            fig.add_annotation(x=mid[0], y=mid[1], text=f"{P[i, j]:.2f}", showarrow=False,
                               font=dict(color=colors[i], size=13))
    centre = pos.mean(axis=0)
    for i in range(n):
        out = pos[i] - centre
        out = out / np.linalg.norm(out)
        lp = pos[i] + out * (R + 0.22)
        fig.add_annotation(x=lp[0], y=lp[1], text=f"↻ {P[i, i]:.2f}", showarrow=False,
                           font=dict(color=colors[i], size=13))
    for i in range(n):
        fig.add_shape(type="circle", xref="x", yref="y", x0=pos[i, 0] - R, x1=pos[i, 0] + R, y0=pos[i, 1] - R,
                      y1=pos[i, 1] + R, fillcolor=colors[i], line=dict(color="white", width=3), layer="below")
    fig.add_scatter(x=pos[:, 0], y=pos[:, 1] - (0.08 if path is not None else 0), mode="text", text=labels,
                    textposition="middle center", textfont=dict(color="white", size=14), hoverinfo="skip")
    if path is not None:
        jit = np.array([0.0, 0.0])
        fig.add_scatter(x=[pos[path[0], 0]], y=[pos[path[0], 1] + 0.16], mode="markers",
                        marker=dict(size=20, color="#0f172a", line=dict(color="white", width=3)), hoverinfo="skip")
        frames = []
        for t, s_ in enumerate(path):
            frames.append(go.Frame(data=[go.Scatter(x=[pos[s_, 0] + jit[0]], y=[pos[s_, 1] + 0.16])], traces=[1],
                                   name=str(t), layout=dict(title=dict(text=f"Step {t}: in <b>{labels[s_]}</b>"))))
        fig.frames = frames
        fig.update_layout(
            title=dict(text=f"Step 0: in <b>{labels[path[0]]}</b>", x=0),
            updatemenus=[dict(type="buttons", direction="left", x=0, y=-0.02, xanchor="left", yanchor="top",
                              buttons=[dict(label="▶ Play", method="animate",
                                            args=[None, dict(frame=dict(duration=speed, redraw=True), fromcurrent=True,
                                                             transition=dict(duration=speed * 0.6,
                                                                             easing="cubic-in-out"))]),
                                       dict(label="⏸ Pause", method="animate",
                                            args=[[None], dict(frame=dict(duration=0, redraw=False),
                                                               mode="immediate", transition=dict(duration=0))])])])
    ylim = 0.85 if n == 2 else 1.75
    fig.update_layout(height=height, showlegend=False, margin=dict(l=10, r=10, t=40, b=40),
                      xaxis=dict(visible=False, range=[-2.0, 2.0]),
                      yaxis=dict(visible=False, range=[-ylim, ylim], scaleanchor="x"))
    return fig


# ======================================================================================
def markov_chains():
    setup()
    header("Markov chains · Lesson 1", "Markov chains",
           "A Markov chain is a system that hops between a set of states, where the chance of where it goes "
           "next depends only on where it is now, not on how it got there. That simple rule is enough to model "
           "weather, web browsing, customer behaviour and credit ratings.")
    st.markdown("""
The rule is called the **Markov property**:
""")
    st.latex(r"P(X_{t+1} = j \mid X_t = i, X_{t-1}, \dots, X_0) = P(X_{t+1} = j \mid X_t = i) = p_{ij}")
    st.markdown("""
All the $p_{ij}$ together form the **transition matrix** $P$. Row $i$ lists where the chain goes from state $i$,
so every row adds up to 1.
""")

    # ---- 1
    section(1, "A two-state chain")
    st.markdown("""
Start with the simplest case: a loan that is either **Current** (paying on time) or **Late** (behind on
payments) each month. Set the two transition probabilities and press ▶ Play to watch one loan wander between
the states. Thicker arrows mean more likely moves.
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        a = st.slider("P(Current → Late)", 0.0, 1.0, 0.15, 0.01)
        b = st.slider("P(Late → Current)", 0.0, 1.0, 0.45, 0.01)
        speed = st.select_slider("Animation speed", ["slow", "normal", "fast"], "normal")
        seed = reseed("mk2_seed", "🎲 New random path")
    P = np.array([[1 - a, a], [b, 1 - b]])
    labels, colors = ["Current", "Late"], [BLUE, ORANGE]
    path = simulate(P, 0, 40, seed)
    with c2:
        show(chain_figure(P, labels, colors, path, height=380,
                          speed={"slow": 1000, "normal": 600, "fast": 250}[speed]), key=f"mk2_{a}_{b}_{seed}")
    with c1:
        st.markdown("**Transition matrix**")
        st.table(pd.DataFrame(P, index=["from Current", "from Late"], columns=["to Current", "to Late"])
                 .style.format("{:.2f}"))

    long = simulate(P, 0, 2000, seed + 99)
    frac = np.cumsum(long == 0) / np.arange(1, len(long) + 1)
    pi_a = b / (a + b) if a + b > 0 else np.nan
    strip = go.Figure(go.Heatmap(z=[long[:150]], colorscale=[[0, BLUE], [1, ORANGE]], showscale=False,
                                 hovertemplate="month %{x}<extra></extra>"))
    style(strip, 110, "First 150 months (blue = Current, orange = Late)", yaxis=dict(visible=False))
    show(strip)
    fig = go.Figure(go.Scatter(x=np.arange(1, len(frac) + 1), y=frac, line=dict(color=BLUE, width=2),
                               name="Share of months spent Current"))
    if np.isfinite(pi_a):
        fig.add_hline(y=pi_a, line_dash="dash", line_color=GREEN, annotation_text=f"π(Current) = {pi_a:.3f}")
    style(fig, 280, "Long-run share of time in Current", xaxis_title="month", yaxis_range=[0, 1])
    show(fig)
    key_idea("Run long enough and the share of time in each state settles to a fixed value, the "
             f"<b>stationary distribution</b> π. For two states, π(Current) = b / (a + b) = {pi_a:.3f}. It does "
             "not depend on where the chain started.")

    # ---- 2
    section(2, "Distributions evolve by matrix multiplication")
    st.markdown("""
Instead of following one loan, follow a whole portfolio. If $\\pi_t$ is the row vector of shares in each
state at time $t$, then next period's shares are
""")
    st.latex(r"\pi_{t+1} = \pi_t P \qquad\Longrightarrow\qquad \pi_t = \pi_0 P^t")
    st.markdown("""
The entry $(P^t)_{ij}$ is the probability of being in state $j$ after $t$ steps when starting in $i$. Below, the
same chain is started from five different initial mixes. They all converge to the same π, which solves
$\\pi = \\pi P$.
""")
    fig = go.Figure()
    for k, p0 in enumerate([0.0, 0.25, 0.5, 0.75, 1.0]):
        v = np.array([p0, 1 - p0])
        traj = [v[0]]
        for _ in range(25):
            v = v @ P
            traj.append(v[0])
        fig.add_scatter(x=np.arange(26), y=traj, mode="lines+markers", name=f"start {p0:.0%} Current",
                        line=dict(color=PALETTE[k]), marker=dict(size=5))
    if np.isfinite(pi_a):
        fig.add_hline(y=pi_a, line_dash="dash", line_color=GRAY)
    style(fig, 330, "Share of the portfolio that is Current", xaxis_title="month t", yaxis_range=[-0.02, 1.02])
    show(fig)
    st.caption("How fast they converge depends on the second eigenvalue of P, which here is 1 − a − b. Try "
               "making a and b both tiny (sticky states) or both close to 1 (the chain flips back and forth).")

    # ---- 3
    section(3, "Build your own chain")
    st.markdown("Edit the matrix (rows are normalised to sum to 1 for you) and watch the diagram, the walk and "
                "the long-run behaviour update.")
    names = ["Sunny", "Cloudy", "Rainy"]
    default = pd.DataFrame([[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.4, 0.4]], index=names, columns=names)
    st.caption("Tap a number to change it. Each row is 'from' a state, each column 'to' a state.")
    edited = st.data_editor(default, use_container_width=True, key="mk3_edit",
                            column_config={c: st.column_config.NumberColumn(min_value=0.0, max_value=10.0,
                                                                             step=0.05, format="%.2f") for c in names})
    M = edited.to_numpy(float).clip(min=0)
    rs = M.sum(axis=1, keepdims=True)
    M = np.where(rs > 0, M / np.where(rs > 0, rs, 1), np.eye(3))
    if (rs == 0).any():
        st.warning("A row of zeros was treated as 'stay put'.")
    c1, c2 = st.columns([1, 1.3])
    with c1:
        t_pow = st.slider("Show the matrix Pᵗ for t =", 1, 30, 1)
        seed3 = reseed("mk3_seed", "🎲 New walk")
        Pt = np.linalg.matrix_power(M, t_pow)
        hm = go.Figure(go.Heatmap(z=Pt, x=[f"to {n}" for n in names], y=[f"from {n}" for n in names], zmin=0, zmax=1,
                                  colorscale="Blues", text=np.round(Pt, 3), texttemplate="%{text}", showscale=False))
        style(hm, 260, f"Pᵗ for t = {t_pow}: rows become identical as t grows", yaxis=dict(autorange="reversed"))
        show(hm)
    with c2:
        cols3 = ["#eab308", "#64748b", BLUE]
        show(chain_figure(M, names, cols3, simulate(M, 0, 40, seed3), height=430),
             key=f"mk3_{hash(M.round(6).tobytes())}_{seed3}")
    pi = stationary(M)
    walk = simulate(M, 0, 5000, seed3 + 7)
    freq = np.bincount(walk, minlength=3) / len(walk)
    fig = go.Figure()
    fig.add_bar(x=names, y=pi, name="Stationary π (solve π = πP)", marker_color=GRAY)
    fig.add_bar(x=names, y=freq, name="Share of 5,000 simulated days", marker_color=PURPLE)
    style(fig, 300, "Long-run behaviour", barmode="group")
    show(fig)
    caveat("Not every chain has a single long-run distribution. If a state can never be left (an "
           "<b>absorbing</b> state, like default), everything ends up there eventually. If the chain cycles "
           "deterministically, it never settles. Try a row like [0, 0, 1] for Rainy.")
    risk_note("Roll-rate models for retail portfolios are Markov chains over delinquency buckets (Current, 30, "
              "60, 90+ days past due, Charged-off). Rating migration, the next lesson, is the same idea for "
              "corporate ratings.")


# ======================================================================================
RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"]
# Illustrative one-year migration matrix (%), loosely in the shape of published agency studies. Not real data.
MIGRATION = np.array([
    [90.00, 8.50, 1.00, 0.30, 0.10, 0.05, 0.03, 0.02],
    [0.60, 90.00, 8.40, 0.60, 0.20, 0.10, 0.05, 0.05],
    [0.05, 2.00, 91.00, 5.90, 0.60, 0.30, 0.07, 0.08],
    [0.02, 0.30, 4.00, 89.50, 4.80, 0.90, 0.30, 0.18],
    [0.02, 0.10, 0.40, 6.00, 83.00, 8.50, 1.00, 0.98],
    [0.00, 0.08, 0.30, 0.40, 6.50, 83.00, 5.00, 4.72],
    [0.00, 0.00, 0.20, 0.40, 1.20, 10.00, 60.00, 28.20],
    [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 100.00],
])
RCOL = ["#1e3a8a", "#1d4ed8", "#3b82f6", "#22c55e", "#eab308", "#f97316", "#ef4444", "#111827"]


def rating_migration():
    setup()
    header("Markov chains · Lesson 2", "Rating migration matrices",
           "Credit ratings drift over time: most issuers keep their rating, some are upgraded or downgraded, a "
           "few default. Treating ratings as a Markov chain turns a one-year migration table into multi-year "
           "default probabilities with nothing more than matrix multiplication.")
    st.markdown("""
A **migration (transition) matrix** records, for borrowers that start the year in each rating (rows), the
share that end the year in each rating (columns). The last column is the one-year PD. Default (**D**) is
**absorbing**: once there, a borrower stays there, so its row is all zeros except a 100% on the diagonal.
""")
    caveat("The numbers below are an <b>illustrative</b> matrix built for teaching. They have a realistic shape "
           "but are not any agency's published statistics.")
    with st.expander("✏️ Edit the one-year matrix (rows are re-normalised)"):
        edited = st.data_editor(pd.DataFrame(MIGRATION, index=RATINGS, columns=RATINGS), use_container_width=True,
                                key="mig_edit")
    M = edited.to_numpy(float).clip(min=0)
    M = M / M.sum(axis=1, keepdims=True)

    section(1, "Reading the one-year matrix")
    z = M * 100
    fig = go.Figure(go.Heatmap(z=np.log10(z + 0.01), x=RATINGS, y=RATINGS, text=np.round(z, 2),
                               texttemplate="%{text}", colorscale="Blues", showscale=False,
                               hovertemplate="from %{y} to %{x}: %{text}%<extra></extra>"))
    style(fig, 430, "One-year migration probabilities (%)", xaxis=dict(title="rating at end of year", side="top"),
          yaxis=dict(title="rating at start of year", autorange="reversed"))
    show(fig)
    st.markdown("""
Notice three patterns that real matrices share: the **diagonal dominates** (ratings are sticky); moves of one
notch are far more common than big jumps; and the **default column rises steeply** as quality falls, roughly
exponentially.
""")

    section(2, "Following individual borrowers")
    c1, c2 = st.columns([1, 2])
    with c1:
        start = st.selectbox("Starting rating", RATINGS[:-1], index=3)
        n_paths = st.slider("Number of borrowers", 1, 40, 15)
        years = st.slider("Years", 5, 30, 10)
        seed = reseed("mig_seed", "🎲 Simulate again")
    s0 = RATINGS.index(start)
    fig = go.Figure()
    defaulted = 0
    for k in range(n_paths):
        pth = simulate(M, s0, years, seed * 1000 + k)
        defaulted += pth[-1] == 7
        fig.add_scatter(x=np.arange(years + 1), y=pth + np.random.default_rng(k).uniform(-0.12, 0.12),
                        mode="lines", line_shape="hv", line=dict(width=2, color=RCOL[min(pth[-1], 7)]), opacity=0.7,
                        hoverinfo="skip")
    style(fig, 400, None, showlegend=False, xaxis_title="year",
          yaxis=dict(tickvals=list(range(8)), ticktext=RATINGS, autorange="reversed", range=[7.5, -0.5]))
    with c2:
        show(fig)
    with c1:
        st.metric(f"Defaulted within {years} years", f"{defaulted} of {n_paths}")

    section(3, "Multi-year horizons: matrix powers")
    st.markdown("""
If next year's move depends only on today's rating (the Markov property) and the matrix is the same every year
(**time-homogeneity**), the $t$-year migration matrix is simply the one-year matrix raised to the power $t$:
""")
    st.latex(r"M^{(t)} = M^t, \qquad \text{cumulative PD}_i(t) = (M^t)_{i,D}")
    c1, c2 = st.columns([1, 2])
    with c1:
        start2 = st.selectbox("Starting rating ", RATINGS[:-1], index=3)
        horizon = st.slider("Horizon t (years)", 1, 30, 5)
    Mt = np.linalg.matrix_power(M, horizon)
    dist = Mt[RATINGS.index(start2)]
    with c1:
        st.metric(f"{horizon}-year cumulative PD", f"{dist[-1]:.2%}")
        st.metric("Still in the same rating", f"{dist[RATINGS.index(start2)]:.1%}")
    with c2:
        fig = go.Figure(go.Bar(x=RATINGS, y=dist, marker_color=RCOL, text=[f"{v:.1%}" for v in dist],
                               textposition="outside"))
        style(fig, 360, f"Where a {start2} borrower ends up after {horizon} year(s)", yaxis_tickformat=".0%",
              showlegend=False)
        show(fig)

    section(4, "The term structure of default risk")
    st.markdown("""
Repeating the calculation for every horizon gives each rating's **cumulative PD curve**. The **marginal PD** in
year $t$ (the chance of defaulting in that year, seen from today) is the increase in the cumulative PD.
""")
    T = 30
    cum = np.array([[np.linalg.matrix_power(M, t)[i, -1] for t in range(1, T + 1)] for i in range(7)])
    logy = st.checkbox("Log scale", True)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for i in range(7):
            fig.add_scatter(x=np.arange(1, T + 1), y=cum[i], name=RATINGS[i], line=dict(color=RCOL[i], width=2.5))
        style(fig, 400, "Cumulative PD", xaxis_title="years", yaxis=dict(type="log" if logy else "linear",
              tickformat=".2%"))
        show(fig)
    with c2:
        marg = np.diff(np.c_[np.zeros(7), cum], axis=1)
        fig = go.Figure()
        for i in range(7):
            fig.add_scatter(x=np.arange(1, T + 1), y=marg[i], name=RATINGS[i], line=dict(color=RCOL[i], width=2.5))
        style(fig, 400, "Marginal (annual) PD", xaxis_title="year", yaxis=dict(type="log" if logy else "linear",
              tickformat=".2%"))
        show(fig)
    key_idea("Good ratings have marginal PDs that <b>rise</b> over time (there is only one way to go from AAA), "
             "while poor ratings have marginal PDs that <b>fall</b>: the weakest borrowers default early, and the "
             "survivors tend to improve. A matrix captures this automatically.")
    risk_note("IFRS 9 and CECL require <b>lifetime</b> expected loss for deteriorated loans. Raising a one-year "
              "(often macro-adjusted, point-in-time) migration matrix to successive powers is one of the most "
              "common ways to build the lifetime PD curve.")
    caveat("Real ratings are not perfectly Markov: recently downgraded firms are more likely to be downgraded "
           "again (<i>rating momentum</i>), and migration rates swing with the economic cycle, so a single "
           "constant matrix understates risk in downturns. Continuous-time <b>generator matrices</b> are used "
           "when PDs for non-integer horizons are needed.")
