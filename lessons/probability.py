"""Probability & statistics lessons: basics, distributions, CLT, inference."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from common import (BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, caveat, header, key_idea, reseed, risk_note,
                    section, setup, show, style)

_rng = np.random.default_rng()


def _history(key, params):
    """A list in session state that is cleared whenever `params` change."""
    ss = st.session_state
    if ss.get(key + "_params") != params:
        ss[key] = []
        ss[key + "_params"] = params
    return ss[key]


# --------------------------------------------------------------------------------------
# Lesson 1: chance events and expectation
# --------------------------------------------------------------------------------------
def basics():
    setup()
    header("Probability · Lesson 1", "Chance events and expectation",
           "Probability is a way of putting a number on uncertainty. In this lesson you will flip a coin and "
           "roll a die hundreds of times and watch the observed frequencies settle on the true probabilities, "
           "then use the same idea to compute the expected loss on a loan book.")

    # ---- 1. Chance events
    section(1, "Chance events")
    st.markdown("""
A **random experiment** is anything whose outcome you can't predict with certainty: a coin toss, a die roll,
whether a borrower repays next year. The list of everything that can happen is the **sample space**; for a
coin it is {Heads, Tails}. An **event** is any collection of outcomes, and its **probability** is a number
between 0 (impossible) and 1 (certain).

One way to read a probability is as a *long-run frequency*. If you could repeat the experiment over and over,
the share of times the event occurs would get closer and closer to its probability. This is the
**law of large numbers**. Set the coin's bias below and start flipping.
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        p = st.slider("True probability of heads", 0.0, 1.0, 0.5, 0.01)
        flips = _history("coin", p)
        b = st.columns(2) + st.columns(2)
        add = 0
        if b[0].button("Flip 1", use_container_width=True):
            add = 1
        if b[1].button("Flip 10", use_container_width=True):
            add = 10
        if b[2].button("Flip 100", use_container_width=True):
            add = 100
        if add:
            flips.extend((_rng.random(add) < p).astype(int).tolist())
        if b[3].button("Reset", key="coin_reset", use_container_width=True):
            flips.clear()
        n, h = len(flips), sum(flips)
        m1, m2 = st.columns(2)
        m1.metric("Flips", n)
        m2.metric("Share of heads", f"{h / n:.3f}" if n else "–")
        if n:
            last = "".join("H" if f else "T" for f in flips[-60:])
            st.markdown(f"<div class='flips'>Last flips: {last}</div>", unsafe_allow_html=True)
    with c2:
        fig = go.Figure()
        fig.add_bar(x=["Heads", "Tails"], y=[p, 1 - p], name="True probability", marker_color=GRAY)
        obs = [h / n, 1 - h / n] if n else [0, 0]
        fig.add_bar(x=["Heads", "Tails"], y=obs, name="Observed frequency", marker_color=BLUE)
        style(fig, 250, "True probability vs observed frequency", barmode="group", yaxis_range=[0, 1])
        show(fig)
        fig = go.Figure()
        if n:
            k = np.arange(1, n + 1)
            run = np.cumsum(flips) / k
            band = 2 * np.sqrt(p * (1 - p) / k)
            fig.add_scatter(x=k, y=np.clip(p + band, 0, 1), line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=k, y=np.clip(p - band, 0, 1), fill="tonexty", line=dict(width=0),
                            fillcolor="rgba(148,163,184,.25)", name="Typical range (±2 SE)", hoverinfo="skip")
            fig.add_scatter(x=k, y=run, name="Running share of heads", line=dict(color=BLUE, width=2))
        fig.add_hline(y=p, line_dash="dash", line_color=ORANGE, annotation_text=f"P(H) = {p:.2f}")
        style(fig, 260, "Running share of heads after each flip", yaxis_range=[0, 1], xaxis_title="Number of flips")
        show(fig)
    key_idea("Any single flip is unpredictable, but the <i>average</i> of many flips is very predictable. "
             "The grey band shows how far the running share typically strays from the truth: it narrows like "
             "1/√n, so to halve the error you need four times as many flips.")

    # ---- 2. Expectation
    section(2, "Expectation and variance")
    st.markdown("""
A **random variable** attaches a number to each outcome, for example the face showing on a die. Its
**expected value** (or mean) is the probability-weighted average of the values it can take:
""")
    st.latex(r"\mathbb{E}[X] = \sum_x x \, P(X = x)")
    st.markdown("""
The expected value is where the long-run *average* of many draws ends up. The **variance**
measures how spread out the values are around that mean: $\\mathrm{Var}(X) = \\mathbb{E}[(X-\\mathbb{E}[X])^2]$.

Load the die by changing the weight of each face, then roll it. The running average of the rolls drifts
towards $\\mathbb{E}[X]$.
""")
    wcols = st.columns(6)
    w = np.array([wcols[i].slider(f"Face {i + 1}", 0, 10, 1, key=f"die_w{i}") for i in range(6)], float)
    if w.sum() == 0:
        w = np.ones(6)
    probs = w / w.sum()
    faces = np.arange(1, 7)
    ex = float((faces * probs).sum())
    var = float(((faces - ex) ** 2 * probs).sum())
    rolls = _history("die", tuple(w))
    c1, c2 = st.columns([1, 2])
    with c1:
        b = st.columns(2)
        add = 0
        if b[0].button("Roll 1", use_container_width=True):
            add = 1
        if b[1].button("Roll 10", use_container_width=True):
            add = 10
        b = st.columns(2)
        if b[0].button("Roll 100", use_container_width=True):
            add = 100
        if b[1].button("Roll 1000", use_container_width=True):
            add = 1000
        if add:
            rolls.extend(_rng.choice(faces, size=add, p=probs).tolist())
        if st.button("Reset die", use_container_width=True):
            rolls.clear()
        st.metric("Expected value E[X]", f"{ex:.3f}")
        st.metric("Average of your rolls", f"{np.mean(rolls):.3f}" if rolls else "–", help=f"{len(rolls)} rolls")
        st.metric("Variance Var(X)", f"{var:.3f}")
    with c2:
        fig = go.Figure()
        fig.add_bar(x=faces, y=probs, name="True probability", marker_color=GRAY)
        if rolls:
            cnt = np.bincount(rolls, minlength=7)[1:] / len(rolls)
            fig.add_bar(x=faces, y=cnt, name="Observed frequency", marker_color=PURPLE)
        style(fig, 250, "Distribution of the die", barmode="group", xaxis=dict(dtick=1))
        show(fig)
        fig = go.Figure()
        if rolls:
            k = np.arange(1, len(rolls) + 1)
            fig.add_scatter(x=k, y=np.cumsum(rolls) / k, name="Running average", line=dict(color=PURPLE))
        fig.add_hline(y=ex, line_dash="dash", line_color=ORANGE, annotation_text=f"E[X] = {ex:.2f}")
        style(fig, 250, "Running average of the rolls", yaxis_range=[1, 6], xaxis_title="Number of rolls")
        show(fig)
    terms = " + ".join(f"{f}\\cdot{p_:.2f}" for f, p_ in zip(faces, probs))
    st.latex(rf"\mathbb{{E}}[X] = {terms} = {ex:.3f}")

    # ---- 3. Expected loss
    section(3, "From expectation to expected loss")
    st.markdown("""
Expectation is the backbone of credit-risk provisioning. A single loan either defaults or it doesn't, so its
loss is a random variable: 0 with probability 1 − PD, and LGD × EAD with probability PD. Its expected value is
the familiar formula
""")
    st.latex(r"\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}")
    st.markdown("""
Because expectation is *linear*, the expected loss of a portfolio is simply the sum of the loans' expected
losses. The full **loss distribution** is a different matter. Below, each scenario simulates one year of
defaults on a portfolio. The **asset correlation** ρ makes defaults bunch together through a shared economic
factor (the one-factor model used in Basel IRB). Turn it up and watch the mean stay put while the tail grows.
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        n_loans = st.slider("Number of loans", 50, 2000, 500, 50)
        pd_ = st.slider("PD per loan (%)", 0.1, 20.0, 2.0, 0.1) / 100
        lgd = st.slider("LGD (%)", 5, 100, 45, 5) / 100
        ead = st.slider("Exposure per loan ($k)", 10, 500, 100, 10)
        rho = st.slider("Asset correlation ρ", 0.0, 0.5, 0.0, 0.01)
    rs = np.random.default_rng(42)
    z = rs.standard_normal(20000)
    cond = stats.norm.cdf((stats.norm.ppf(pd_) - np.sqrt(rho) * z) / np.sqrt(1 - rho))
    losses = rs.binomial(n_loans, cond) * lgd * ead
    el = n_loans * pd_ * lgd * ead
    var999 = np.quantile(losses, 0.999)
    with c1:
        st.metric("Expected loss (formula)", f"${el:,.0f}k")
        st.metric("Average simulated loss", f"${losses.mean():,.0f}k")
        st.metric("99.9% loss quantile", f"${var999:,.0f}k", help="Unexpected loss = quantile − EL")
    with c2:
        fig = go.Figure(go.Histogram(x=losses, nbinsx=60, marker_color=BLUE, histnorm="probability",
                                     name="Simulated annual loss"))
        fig.add_vline(x=el, line_color=ORANGE, line_dash="dash", annotation_text="EL")
        fig.add_vline(x=var999, line_color=RED, line_dash="dot", annotation_text="99.9%")
        style(fig, 430, "Distribution of portfolio loss over 20,000 simulated years",
              xaxis_title="Loss ($k)", yaxis_title="Share of scenarios", showlegend=False)
        show(fig)
    risk_note("Provisions (IFRS 9 / CECL) are built on <b>expected</b> loss. Capital is held for the "
              "<b>unexpected</b> loss: the gap between EL and a far-tail quantile. Correlation does not change "
              "EL, but it is the main reason the tail is fat.")


# --------------------------------------------------------------------------------------
# Lesson 2: probability distributions
# --------------------------------------------------------------------------------------
DISCRETE = {
    "Bernoulli": dict(
        params=[("p", 0.01, 0.99, 0.3, 0.01)], dist=lambda p: stats.bernoulli(p),
        formula=r"P(X = k) = p^k (1-p)^{1-k}, \quad k \in \{0, 1\}",
        what="A single yes/no trial that succeeds with probability p. Every other discrete distribution on this "
             "page is built from Bernoulli trials in some way.",
        risk="Whether one borrower defaults within the year: X = 1 with probability PD."),
    "Binomial": dict(
        params=[("n", 1, 100, 20, 1), ("p", 0.01, 0.99, 0.1, 0.01)], dist=lambda n, p: stats.binom(n, p),
        formula=r"P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}, \quad k = 0, \dots, n",
        what="The number of successes in n independent Bernoulli trials that all have the same probability p. "
             "Mean np, variance np(1−p).",
        risk="The number of defaults among n independent loans with the same PD. It is the null distribution "
             "behind the binomial test used to backtest PD models."),
    "Poisson": dict(
        params=[("λ", 0.1, 30.0, 4.0, 0.1)], dist=lambda l: stats.poisson(l),
        formula=r"P(X = k) = \frac{e^{-\lambda}\lambda^k}{k!}, \quad k = 0, 1, 2, \dots",
        what="Counts of rare, independent events in a fixed window, when they happen at an average rate λ. "
             "Mean and variance both equal λ. It is the limit of the binomial when n is large and p is small.",
        risk="Number of defaults in a large granular portfolio (the CreditRisk+ model) or number of "
             "operational-loss events per year."),
    "Geometric": dict(
        params=[("p", 0.01, 0.99, 0.2, 0.01)], dist=lambda p: stats.geom(p),
        formula=r"P(X = k) = (1-p)^{k-1} p, \quad k = 1, 2, \dots",
        what="The number of trials up to and including the first success. Mean 1/p. It is memoryless: having "
             "already waited does not change how long you still have to wait.",
        risk="With a constant annual PD, the year in which a borrower first defaults. A 5% PD means an average "
             "wait of 20 years."),
}

CONTINUOUS = {
    "Normal": dict(
        params=[("μ", -5.0, 5.0, 0.0, 0.1), ("σ", 0.1, 5.0, 1.0, 0.1)], dist=lambda m, s: stats.norm(m, s),
        formula=r"f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{(x-\mu)^2}{2\sigma^2}}",
        what="The bell curve. Symmetric around μ; about 68% of the mass lies within one σ and 95% within two. "
             "The central limit theorem explains why it appears whenever many small effects add up.",
        risk="The latent 'asset value' driver in the Merton and Vasicek models; Φ⁻¹(PD) is the default "
             "threshold."),
    "Uniform": dict(
        params=[("a", -5.0, 5.0, 0.0, 0.1), ("width", 0.1, 10.0, 1.0, 0.1)],
        dist=lambda a, w: stats.uniform(a, w),
        formula=r"f(x) = \frac{1}{b-a}, \quad a \le x \le b",
        what="Every value between a and b is equally likely. Random-number generators produce Uniform(0, 1) "
             "draws, and every other distribution can be made from them through the inverse CDF.",
        risk="Monte Carlo simulation of defaults: a borrower defaults when a uniform draw falls below the PD."),
    "Exponential": dict(
        params=[("λ", 0.1, 5.0, 1.0, 0.1)], dist=lambda l: stats.expon(scale=1 / l),
        formula=r"f(x) = \lambda e^{-\lambda x}, \quad x \ge 0",
        what="Waiting time until an event that happens at a constant rate λ. The continuous cousin of the "
             "geometric distribution, and also memoryless.",
        risk="Time to default under a constant hazard rate λ: P(default by t) = 1 − e^{−λt}. This is how "
             "reduced-form models turn CDS spreads into PDs."),
    "Log-normal": dict(
        params=[("μ", -1.0, 2.0, 0.0, 0.05), ("σ", 0.1, 1.5, 0.5, 0.05)],
        dist=lambda m, s: stats.lognorm(s, scale=np.exp(m)),
        formula=r"f(x) = \frac{1}{x\sigma\sqrt{2\pi}} e^{-\frac{(\ln x-\mu)^2}{2\sigma^2}}, \quad x > 0",
        what="X is log-normal when ln X is normal. Positive and right-skewed: growth that compounds "
             "multiplicatively ends up log-normal.",
        risk="Firm asset values in the Merton model, and the size of individual losses."),
    "Beta": dict(
        params=[("α", 0.1, 10.0, 2.0, 0.1), ("β", 0.1, 10.0, 5.0, 0.1)], dist=lambda a, b: stats.beta(a, b),
        formula=r"f(x) = \frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}, \quad 0 \le x \le 1",
        what="A flexible shape for quantities that live between 0 and 1. With α = β = 1 it is uniform; "
             "α < 1 and β < 1 give a U shape.",
        risk="Recovery rates and LGDs, which often pile up near 0% and 100%. Also the standard prior for a PD "
             "in Bayesian estimation (see the Bayesian inference lesson)."),
    "Student's t": dict(
        params=[("ν", 1.0, 30.0, 3.0, 0.5)], dist=lambda v: stats.t(v),
        formula=r"f(x) \propto \left(1 + \frac{x^2}{\nu}\right)^{-\frac{\nu+1}{2}}",
        what="Looks like the normal but with heavier tails. Small ν means extreme values are much more common; "
             "as ν grows it becomes the standard normal.",
        risk="Fat-tailed returns, and the t-copula, which produces more joint defaults in a crisis than the "
             "Gaussian copula."),
    "Gamma": dict(
        params=[("k", 0.5, 10.0, 2.0, 0.1), ("θ", 0.1, 5.0, 1.0, 0.1)], dist=lambda k, t: stats.gamma(k, scale=t),
        formula=r"f(x) = \frac{x^{k-1}e^{-x/\theta}}{\Gamma(k)\theta^k}, \quad x > 0",
        what="A sum of k exponential waiting times (for whole-number k). Positive and right-skewed.",
        risk="CreditRisk+ uses a gamma-distributed default-rate multiplier to make defaults cluster."),
}


def _fmt(v):
    return f"{v:.3f}" if np.isfinite(v) else "undefined"


def distributions():
    setup()
    header("Probability · Lesson 2", "Probability distributions",
           "A probability distribution describes every value a random variable can take and how likely each "
           "one is. Pick a distribution, move its parameters, and see how the shape, the mean and the "
           "probability of a range respond.")
    st.markdown("""
A **discrete** random variable takes separate values (0, 1, 2, …) and is described by a **probability mass
function** (PMF): the height of each bar *is* a probability. A **continuous** random variable can take any value
in a range and is described by a **probability density function** (PDF). For a density, single points have zero
probability; what matters is **area**, so $P(a \\le X \\le b) = \\int_a^b f(x)\\,dx$.

Both kinds have a **cumulative distribution function** (CDF), $F(x) = P(X \\le x)$, which climbs from 0 to 1.
The probability of a range is just the rise of the CDF across it: $P(a < X \\le b) = F(b) - F(a)$.
""")
    section(1, "Explore a distribution")
    c1, c2 = st.columns([1, 2])
    with c1:
        kind = st.radio("Type", ["Discrete", "Continuous"], horizontal=True)
        table = DISCRETE if kind == "Discrete" else CONTINUOUS
        name = st.selectbox("Distribution", list(table))
        spec = table[name]
        vals = [st.slider(lbl, lo, hi, d, s, key=f"dist_{name}_{lbl}") for lbl, lo, hi, d, s in spec["params"]]
        dist = spec["dist"](*vals)
        mean, var = (float(v) for v in dist.stats("mv"))
        sd = np.sqrt(var) if np.isfinite(var) else np.nan
        centre = mean if np.isfinite(mean) else float(dist.median())
        spread = sd if np.isfinite(sd) else float(dist.ppf(0.75) - dist.ppf(0.25))

        if kind == "Discrete":
            lo, hi = int(dist.ppf(0.0005)), int(dist.ppf(0.9995))
            hi = max(hi, lo + 1)
            a0 = int(np.clip(round(centre - spread), lo, hi))
            b0 = int(np.clip(round(centre + spread), lo, hi))
            a, b = st.slider("Range [a, b] to measure", lo, hi, (a0, b0), key=f"rng_{name}_{vals}")
            prob = dist.cdf(b) - dist.cdf(a - 1)
        else:
            lo, hi = float(dist.ppf(0.001)), float(dist.ppf(0.999))
            if name == "Student's t":
                lo, hi = max(lo, -10.0), min(hi, 10.0)
            span = hi - lo
            lo, hi = lo - 0.06 * span, hi + 0.06 * span
            s0, s1 = dist.support()
            if name != "Uniform":
                lo = max(lo, s0) if np.isfinite(s0) else lo
                hi = min(hi, s1) if np.isfinite(s1) else hi
            a0 = float(np.clip(centre - spread, lo, hi))
            b0 = float(np.clip(centre + spread, lo, hi))
            a, b = st.slider("Range [a, b] to measure", lo, hi, (a0, b0), step=(hi - lo) / 200,
                             key=f"rng_{name}_{vals}", format="%.2f")
            prob = dist.cdf(b) - dist.cdf(a)
        show_cdf = st.checkbox("Show the CDF", value=True)
        sample = st.checkbox("Overlay random samples", value=False)
        n_s = st.slider("Sample size", 10, 5000, 500, 10, disabled=not sample)

    with c2:
        st.latex(spec["formula"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean", _fmt(mean))
        m2.metric("Variance", _fmt(var))
        m3.metric(f"P({a:.4g} ≤ X ≤ {b:.4g})", f"{prob:.4f}")
        fig = go.Figure()
        if kind == "Discrete":
            k = np.arange(lo, hi + 1)
            pm = dist.pmf(k)
            inside = (k >= a) & (k <= b)
            fig.add_bar(x=k, y=pm, marker_color=np.where(inside, ORANGE, BLUE), name="PMF")
            if sample:
                draws = dist.rvs(size=n_s, random_state=_rng)
                cnt = np.array([(draws == kk).mean() for kk in k])
                fig.add_scatter(x=k, y=cnt, mode="markers", name="Sample frequency",
                                marker=dict(color=GREEN, size=9, symbol="diamond"))
        else:
            x = np.linspace(lo, hi, 600)
            y = dist.pdf(x)
            y = np.where(np.isfinite(y), y, np.nan)
            if sample:
                draws = dist.rvs(size=n_s, random_state=_rng)
                draws = draws[(draws >= lo) & (draws <= hi)]
                fig.add_histogram(x=draws, histnorm="probability density", name="Sample",
                                  xbins=dict(start=lo, end=hi, size=(hi - lo) / 40),
                                  marker_color="rgba(22,163,74,.35)")
            xs = np.linspace(a, b, 300)
            ys = dist.pdf(xs)
            ys = np.where(np.isfinite(ys), ys, np.nan)
            fig.add_scatter(x=np.r_[a, xs, b], y=np.r_[0, ys, 0], fill="toself", fillcolor="rgba(249,115,22,.35)",
                            line=dict(width=0), name=f"Area = {prob:.3f}")
            fig.add_scatter(x=x, y=y, name="PDF", line=dict(color=BLUE, width=3))
            finite = y[np.isfinite(y)]
            if finite.size and finite.max() > 8 * np.nanmedian(finite) + 1e-9:
                fig.update_yaxes(range=[0, np.nanpercentile(finite, 97) * 1.4])
        style(fig, 330, "PMF (bar height = probability)" if kind == "Discrete" else "PDF (area = probability)",
              barmode="overlay")
        if kind == "Discrete":
            fig.update_xaxes(dtick=1 if hi - lo <= 20 else None, tickformat="d")
        show(fig)
        if show_cdf:
            fig = go.Figure()
            if kind == "Discrete":
                k = np.arange(lo - 1, hi + 2)
                fig.add_scatter(x=k, y=dist.cdf(k), line_shape="hv", line=dict(color=PURPLE, width=3), name="CDF")
                fa, fb = dist.cdf(a - 1), dist.cdf(b)
            else:
                x = np.linspace(lo, hi, 600)
                fig.add_scatter(x=x, y=dist.cdf(x), line=dict(color=PURPLE, width=3), name="CDF")
                fa, fb = dist.cdf(a), dist.cdf(b)
            fig.add_hline(y=fa, line_dash="dot", line_color=GRAY)
            fig.add_hline(y=fb, line_dash="dot", line_color=GRAY)
            fig.add_shape(type="rect", xref="paper", x0=0, x1=0.02, y0=fa, y1=fb, fillcolor=ORANGE, line_width=0)
            fig.add_annotation(xref="paper", x=0.03, y=(fa + fb) / 2, text=f"F(b) − F(a) = {fb - fa:.3f}",
                               showarrow=False, xanchor="left", font=dict(color=ORANGE))
            style(fig, 250, "CDF  F(x) = P(X ≤ x)", yaxis_range=[0, 1.02], showlegend=False)
            if kind == "Discrete":
                fig.update_xaxes(dtick=1 if hi - lo <= 20 else None, tickformat="d")
            show(fig)
    key_idea(f"<b>{name}.</b> {spec['what']}")
    risk_note(spec["risk"])


# --------------------------------------------------------------------------------------
# Lesson 3: central limit theorem
# --------------------------------------------------------------------------------------
def _bimodal(r, size):
    pick = r.random(size) < 0.5
    return np.where(pick, r.normal(-2, 0.6, size), r.normal(2, 0.6, size))


POPULATIONS = {
    "Exponential (skewed)": (lambda r, s: r.exponential(1.0, s), 1.0, 1.0),
    "Uniform": (lambda r, s: r.random(s), 0.5, np.sqrt(1 / 12)),
    "Defaults (PD 5%)": (lambda r, s: (r.random(s) < 0.05).astype(float), 0.05, np.sqrt(0.05 * 0.95)),
    "Bimodal": (_bimodal, 0.0, np.sqrt(4 + 0.36)),
    "Log-normal (long tail)": (lambda r, s: r.lognormal(0, 0.9, s), np.exp(0.405),
                                     np.sqrt((np.exp(0.81) - 1) * np.exp(0.81))),
}


def clt():
    setup()
    header("Probability · Lesson 3", "The central limit theorem",
           "Take almost any population, however lopsided, draw a sample, and compute its average. Do it again "
           "and again. The averages form a bell curve, and the bell gets narrower as the samples get bigger. "
           "This is why the normal distribution is everywhere in statistics.")
    st.markdown("""
Suppose $X_1, \\dots, X_n$ are independent draws from a population with mean $\\mu$ and standard deviation
$\\sigma$. The **sample mean** $\\bar X = \\frac{1}{n}\\sum X_i$ is itself a random variable: a different sample
gives a different average. The central limit theorem says that for large enough $n$
""")
    st.latex(r"\bar X \;\approx\; \mathcal{N}\!\left(\mu,\; \frac{\sigma^2}{n}\right)")
    st.markdown("whatever the shape of the population, as long as its variance is finite. The standard deviation "
                "of $\\bar X$, $\\sigma/\\sqrt{n}$, is called the **standard error**.")
    section(1, "Watch the averages become normal")
    c1, c2 = st.columns([1, 2])
    with c1:
        pop = st.selectbox("Population", list(POPULATIONS))
        n = st.slider("Sample size n (draws per average)", 1, 200, 5)
        reps = st.slider("Number of samples", 100, 5000, 2000, 100)
        seed = reseed("clt_seed")
    sampler, mu, sigma = POPULATIONS[pop]
    r = np.random.default_rng(seed)
    population = sampler(r, 20000)
    means = sampler(r, (reps, n)).mean(axis=1)
    se = sigma / np.sqrt(n)
    with c1:
        st.metric("Theory: standard error σ/√n", f"{se:.4f}")
        st.metric("Observed SD of the averages", f"{means.std(ddof=1):.4f}")
        st.metric("Skewness of the averages", f"{stats.skew(means):.3f}", help="0 for a perfect bell curve")
    with c2:
        fig = go.Figure(go.Histogram(x=population, nbinsx=60, histnorm="probability density", marker_color=GRAY))
        fig.add_vline(x=mu, line_dash="dash", line_color=ORANGE, annotation_text="μ")
        style(fig, 250, "The population (one draw at a time)", showlegend=False)
        show(fig)
        fig = go.Figure(go.Histogram(x=means, nbinsx=50, histnorm="probability density", marker_color=BLUE,
                                     name=f"{reps} sample means"))
        xs = np.linspace(means.min(), means.max(), 300)
        fig.add_scatter(x=xs, y=stats.norm.pdf(xs, mu, se), line=dict(color=ORANGE, width=3),
                        name="CLT prediction N(μ, σ²/n)")
        style(fig, 300, f"Distribution of the sample mean (n = {n})")
        show(fig)
    key_idea("Start with n = 1: the averages look exactly like the population. Push n up and the histogram "
             "turns into a bell that tightens around μ. Skewed or discrete populations (try "
             "'Defaults (PD 5%)') need a larger n before the bell looks right.")
    risk_note("An observed default rate is an average of 0/1 default indicators. For a portfolio of n loans it "
              "is roughly normal with mean PD and standard error √(PD(1−PD)/n), which is how confidence "
              "intervals for default rates and the 'traffic-light' tests in PD validation are built. With low "
              "PDs and small n the normal approximation breaks down, so the exact binomial is used instead.")
    caveat("The theorem needs independent draws and a finite variance. Defaults that are correlated through the "
           "economic cycle are <i>not</i> independent, so the real spread of yearly default rates is much "
           "wider than σ/√n suggests.")


# --------------------------------------------------------------------------------------
# Lesson 4: frequentist inference
# --------------------------------------------------------------------------------------
def inference():
    setup()
    header("Statistics · Lesson 4", "Estimation, confidence intervals and tests",
           "In practice we never see the true parameters; we see data. Frequentist inference asks how an "
           "estimate would behave if we could repeat the data-collection many times, and uses that to say how "
           "much to trust it.")

    # ---- 1. Estimators
    section(1, "An estimate is a random variable")
    st.markdown("""
Say a portfolio has a true one-year PD that we want to learn. We observe $n$ loans and count $k$ defaults. The
natural **estimator** is the observed default rate $\\hat p = k/n$. Another year, another set of borrowers, a
different $\\hat p$. The spread of $\\hat p$ across these imaginary repetitions is its **sampling distribution**.
A good estimator is centred on the truth (**unbiased**) and has a small spread (**low variance**).
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        p_true = st.slider("True PD (%)", 0.5, 20.0, 3.0, 0.5, key="inf_p") / 100
        n = st.slider("Loans observed per sample", 20, 5000, 300, 10, key="inf_n")
        seed = reseed("inf_seed1")
    est = np.random.default_rng(seed).binomial(n, p_true, 3000) / n
    se = np.sqrt(p_true * (1 - p_true) / n)
    with c1:
        st.metric("Mean of the estimates", f"{est.mean():.4f}")
        st.metric("Standard error √(p(1−p)/n)", f"{se:.4f}")
    with c2:
        fig = go.Figure(go.Histogram(x=est, xbins=dict(size=1 / n) if n < 400 else None, marker_color=BLUE,
                                     histnorm="probability"))
        fig.add_vline(x=p_true, line_color=ORANGE, line_dash="dash", annotation_text="true PD")
        style(fig, 320, "Estimated default rate across 3,000 repeated samples", xaxis_title="p̂ = k / n",
              xaxis_tickformat=".1%", showlegend=False)
        show(fig)

    # ---- 2. Confidence intervals
    section(2, "Confidence intervals")
    st.markdown("""
A **confidence interval** turns an estimate into a range: $\\bar x \\pm t^{*}\\, s/\\sqrt{n}$. The "95%" refers to
the *procedure*, not to any one interval: if you repeated the study many times, about 95% of the intervals you
built would contain the true value. Each horizontal line below is one study measuring the average LGD of a
loan book whose true mean is 40%. Red intervals missed.
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        conf = st.slider("Confidence level (%)", 50, 99, 95) / 100
        n_ci = st.slider("Observations per study", 3, 200, 20)
        seed = reseed("inf_seed2", "🎲 Run 100 new studies")
    mu, sigma = 40.0, 25.0
    data = np.random.default_rng(1000 + seed).normal(mu, sigma, (100, n_ci))
    xb, s = data.mean(1), data.std(1, ddof=1)
    half = stats.t.ppf(0.5 + conf / 2, n_ci - 1) * s / np.sqrt(n_ci)
    lo, hi = xb - half, xb + half
    hit = (lo <= mu) & (mu <= hi)
    with c1:
        st.metric("Intervals containing the truth", f"{hit.sum()} / 100")
        st.metric("Average interval width", f"{(2 * half).mean():.1f} pts")
    with c2:
        fig = go.Figure()
        for ok, col, nm in [(True, BLUE, "Contains μ"), (False, RED, "Misses μ")]:
            idx = np.where(hit == ok)[0]
            xs, ys = [], []
            for i in idx:
                xs += [lo[i], hi[i], None]
                ys += [i, i, None]
            fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=2), name=nm)
            fig.add_scatter(x=xb[idx], y=idx, mode="markers", marker=dict(color=col, size=4), showlegend=False)
        fig.add_vline(x=mu, line_color=ORANGE, line_dash="dash", annotation_text="true mean 40%")
        style(fig, 520, f"100 studies, {conf:.0%} confidence intervals", xaxis_title="Average LGD (%)",
              yaxis=dict(showticklabels=False, title="study"))
        show(fig)
    key_idea("Raise the confidence level and the intervals get wider, so fewer miss. Add observations and they "
             "get narrower at the same confidence. You trade width for certainty.")

    # ---- 3. Hypothesis test
    section(3, "Hypothesis testing: backtesting a PD")
    st.markdown("""
A model says the PD of a rating grade is $p_0$. Last year $n$ loans were in that grade and $k$ defaulted. Is
that consistent with the model? A **hypothesis test** assumes the model is right (the **null hypothesis**,
$H_0: p = p_0$) and asks how surprising the data would be. Under $H_0$ the number of defaults is
Binomial($n$, $p_0$). The **p-value** is the probability of seeing $k$ *or more* defaults if $H_0$ were true.
A small p-value (below the chosen significance level α) is evidence the PD is too low.
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        p0 = st.slider("Model PD p₀ (%)", 0.2, 10.0, 2.0, 0.1) / 100
        n_b = st.slider("Loans in the grade", 50, 5000, 1000, 50)
        exp_k = n_b * p0
        k_max = int(stats.binom.ppf(0.99999, n_b, p0)) + 5
        k_obs = st.slider("Observed defaults k", 0, k_max, int(round(exp_k * 1.4)))
        alpha = st.select_slider("Significance level α", [0.01, 0.05, 0.10], 0.05)
    null = stats.binom(n_b, p0)
    pval = null.sf(k_obs - 1)
    with c1:
        st.metric("Expected defaults under H₀", f"{exp_k:.1f}")
        st.metric("p-value P(K ≥ k | H₀)", f"{pval:.4f}")
    with c2:
        ks = np.arange(0, k_max + 1)
        fig = go.Figure(go.Bar(x=ks, y=null.pmf(ks), marker_color=np.where(ks >= k_obs, RED, GRAY)))
        fig.add_vline(x=k_obs, line_color=RED, annotation_text=f"observed k = {k_obs}")
        style(fig, 330, "Number of defaults if the model PD were correct", xaxis_title="defaults",
              yaxis_title="probability", showlegend=False)
        show(fig)
    if pval < alpha:
        st.error(f"p-value {pval:.4f} < α = {alpha}: reject H₀. That many defaults would be unusual if the PD "
                 f"really were {p0:.1%}.")
    else:
        st.success(f"p-value {pval:.4f} ≥ α = {alpha}: no evidence against the model PD of {p0:.1%}.")
    risk_note("This one-sided binomial test is a standard PD-backtesting tool. Many banks show the result as a "
              "traffic light: green, amber and red zones set by two significance levels.")
    caveat("Failing to reject is not proof the model is right: with few loans or a low PD, the test has little "
           "power to detect anything. And because real defaults are correlated, the plain binomial test "
           "rejects good models too often in a downturn.")
