"""Bayesian lessons: conditional probability / Bayes' theorem, and Bayesian updating of a PD."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from common import (BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, caveat, header, key_idea, risk_note, section,
                    setup, show, style)


def conditional():
    setup()
    header("Bayesian thinking · Lesson 1", "Conditional probability and Bayes' theorem",
           "Learning something new changes the odds. Conditional probability makes that precise, and Bayes' "
           "theorem lets you turn it around: from 'how often does a defaulter trigger the warning?' to 'given "
           "the warning fired, how likely is a default?'")
    st.markdown("""
The **conditional probability** of A given B is the probability of A once we know B happened. We shrink the
world to the cases where B is true and ask what fraction of *those* also have A:
""")
    st.latex(r"P(A \mid B) = \frac{P(A \cap B)}{P(B)}")
    st.markdown("""
Order matters: $P(A\\mid B)$ and $P(B\\mid A)$ can be wildly different. **Bayes' theorem** connects them:
""")
    st.latex(r"P(D \mid +) = \frac{P(+ \mid D)\,P(D)}{P(+ \mid D)\,P(D) + P(+ \mid \text{no }D)\,P(\text{no }D)}")
    st.markdown("""
Our running example is an **early-warning system** that flags borrowers who look likely to default.
*D* = the borrower defaults in the next year, *+* = the system flags them.
- the **prior** $P(D)$ is the portfolio PD before looking at the flag;
- the **hit rate** (sensitivity) $P(+\\mid D)$ is how often actual defaulters get flagged;
- the **false-alarm rate** $P(+\\mid \\text{no }D)$ is how often good borrowers get flagged anyway.
""")
    c = st.columns(3)
    prior = c[0].slider("Prior PD, P(D) (%)", 0.5, 40.0, 5.0, 0.5) / 100
    sens = c[1].slider("Hit rate, P(+ | D) (%)", 50, 100, 90) / 100
    fpr = c[2].slider("False-alarm rate, P(+ | no D) (%)", 1, 50, 10) / 100
    p_flag = sens * prior + fpr * (1 - prior)
    post = sens * prior / p_flag
    post_neg = (1 - sens) * prior / (1 - p_flag)

    section(1, "See the probabilities as areas")
    st.markdown("""
Picture the whole portfolio as a unit square. The column on the left is the defaulters, its width is the prior
PD. Inside each column, the darker block is the share that gets flagged. Once the flag fires, only the two
dark blocks matter, and $P(D\\mid +)$ is the red block's share of that dark total.
""")
    fig = go.Figure()
    rects = [
        (0, prior, 0, sens, RED, "Default & flagged"),
        (0, prior, sens, 1, "rgba(220,38,38,.25)", "Default & not flagged"),
        (prior, 1, 0, fpr, ORANGE, "No default & flagged"),
        (prior, 1, fpr, 1, "rgba(148,163,184,.25)", "No default & not flagged"),
    ]
    for x0, x1, y0, y1, col, nm in rects:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, fillcolor=col, line=dict(color="white", width=2))
        fig.add_scatter(x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers", marker=dict(size=1, color=col),
                        name=f"{nm}: {(x1 - x0) * (y1 - y0):.2%}", hovertemplate=f"{nm}<br>area "
                        f"{(x1 - x0) * (y1 - y0):.2%}<extra></extra>")
    fig.add_annotation(x=prior / 2, y=1.04, text=f"Default<br>{prior:.1%}", showarrow=False, yanchor="bottom")
    fig.add_annotation(x=(1 + prior) / 2, y=1.04, text=f"No default {1 - prior:.1%}", showarrow=False,
                       yanchor="bottom")
    style(fig, 380, None, xaxis=dict(range=[0, 1], visible=False), yaxis=dict(range=[0, 1.15], visible=False),
          legend=dict(orientation="v", x=1.02, y=0.5))
    show(fig)
    st.latex(rf"P(D \mid +) = \frac{{{sens:.2f} \times {prior:.3f}}}{{{sens:.2f} \times {prior:.3f} + "
             rf"{fpr:.2f} \times {1 - prior:.3f}}} = \mathbf{{{post:.1%}}}".replace("%", r"\%"))
    m = st.columns(3)
    m[0].metric("Share of book flagged", f"{p_flag:.1%}")
    m[1].metric("PD given flagged, P(D | +)", f"{post:.1%}", delta=f"{post - prior:+.1%} vs prior")
    m[2].metric("PD given not flagged, P(D | −)", f"{post_neg:.2%}", delta=f"{post_neg - prior:+.2%} vs prior",
                delta_color="inverse")

    section(2, "Count it out: 1,000 borrowers")
    st.markdown("""
Percentages are easy to misread. The same calculation as counts ("natural frequencies") is much more intuitive.
Each dot is a borrower.
""")
    N = 1000
    n_d = int(round(prior * N))
    tp = int(round(sens * n_d))
    fp = int(round(fpr * (N - n_d)))
    groups = [(tp, RED, "Defaults, flagged"), (n_d - tp, "rgba(220,38,38,.35)", "Defaults, missed"),
              (fp, ORANGE, "Good, false alarm"), (N - n_d - fp, "rgba(148,163,184,.45)", "Good, not flagged")]
    cols, rows = 50, 20
    fig = go.Figure()
    i = 0
    for cnt, col, nm in groups:
        idx = np.arange(i, i + cnt)
        fig.add_scatter(x=idx % cols, y=-(idx // cols), mode="markers", name=f"{nm} ({cnt})",
                        marker=dict(color=col, size=9), hoverinfo="name")
        i += cnt
    style(fig, 330, None, xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
    show(fig)
    st.markdown(f"""
Of **{N}** borrowers, **{n_d}** will default. The system flags **{tp}** of them, plus **{fp}** good borrowers by
mistake. So of the **{tp + fp}** flagged borrowers, only **{tp}** actually default: {tp}/{tp + fp} ≈
**{tp / max(tp + fp, 1):.0%}**.
""")
    key_idea("When the event is rare, false alarms from the huge majority can swamp the true hits. Even a 90% "
             "accurate signal can leave most flagged borrowers perfectly fine. Ignoring the prior is called "
             "<b>base-rate neglect</b>.")

    section(3, "How the prior drives the answer")
    pr = np.linspace(0.001, 0.6, 300)
    po = sens * pr / (sens * pr + fpr * (1 - pr))
    fig = go.Figure()
    fig.add_scatter(x=pr, y=po, name="P(D | +)", line=dict(color=RED, width=3))
    fig.add_scatter(x=pr, y=pr, name="No information (posterior = prior)", line=dict(color=GRAY, dash="dash"))
    fig.add_scatter(x=[prior], y=[post], mode="markers", marker=dict(size=12, color=RED), name="Your setting")
    style(fig, 330, "Posterior PD after a flag, as a function of the prior PD", xaxis_title="prior PD",
          yaxis_title="posterior PD", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    show(fig)
    st.markdown("The same information is often cleaner in **odds** form. The flag multiplies the odds of default "
                "by the **likelihood ratio**:")
    lr = sens / fpr
    st.latex(rf"\underbrace{{\frac{{P(D\mid +)}}{{P(\text{{no }}D\mid +)}}}}_{{\text{{posterior odds}}}} = "
             rf"\underbrace{{\frac{{P(D)}}{{P(\text{{no }}D)}}}}_{{\text{{prior odds}}}} \times "
             rf"\underbrace{{\frac{{P(+\mid D)}}{{P(+\mid \text{{no }}D)}}}}_{{\text{{LR}} = {lr:.1f}}}")
    risk_note("Scorecards are calibrated to the portfolio's central tendency (the prior). If you move a model to "
              "a book with a different default rate, the same score implies a different PD. Logistic regression "
              "works in exactly this log-odds world: each variable adds to the log-odds, like a likelihood ratio.")


def bayesian_inference():
    setup()
    header("Bayesian thinking · Lesson 2", "Bayesian inference: learning a PD from data",
           "Instead of a single best guess, Bayesian inference keeps a whole distribution of beliefs about an "
           "unknown quantity, and updates it each time data arrives. It is especially handy when data is scarce, "
           "such as low-default portfolios.")
    st.markdown("""
We want to learn a portfolio's PD, call it $\\theta$. The Bayesian recipe has three ingredients:

1. a **prior** $p(\\theta)$: what we believe before seeing data (from experts, agency data, a similar book);
2. a **likelihood** $p(\\text{data}\\mid\\theta)$: how probable the data is for each value of $\\theta$. For
   $k$ defaults out of $n$ loans it is binomial, $\\theta^k(1-\\theta)^{n-k}$;
3. the **posterior** $p(\\theta \\mid \\text{data}) \\propto p(\\text{data}\\mid\\theta)\\, p(\\theta)$:
   updated beliefs.

With a **Beta(α, β)** prior the posterior is again a Beta, so the update is just counting:
""")
    st.latex(r"\theta \sim \text{Beta}(\alpha, \beta) \;\;\xrightarrow{\;k \text{ defaults in } n\;}\;\; "
             r"\theta \mid \text{data} \sim \text{Beta}(\alpha + k,\; \beta + n - k)")
    st.markdown("You can read α as 'prior defaults' and β as 'prior survivors': the prior is worth α + β "
                "pseudo-observations.")

    section(1, "Prior × likelihood = posterior")
    c1, c2 = st.columns([1, 2.4])
    with c1:
        st.markdown("**Prior**")
        a = st.slider("α (prior defaults)", 0.5, 50.0, 2.0, 0.5)
        b = st.slider("β (prior non-defaults)", 1.0, 500.0, 60.0, 1.0)
        st.markdown("**Data**")
        n = st.slider("Loans observed n", 0, 2000, 100, 10)
        k = st.slider("Defaults observed k", 0, max(n, 1), min(1, n))
        k = min(k, n)
    prior = stats.beta(a, b)
    postd = stats.beta(a + k, b + n - k)
    upper = min(1.0, max(prior.ppf(0.995), postd.ppf(0.999), (k + 1) / (n + 2) * 2.5, 0.02))
    x = np.linspace(1e-5, upper, 800)
    fig = go.Figure()
    fig.add_scatter(x=x, y=prior.pdf(x), name="Prior", line=dict(color=GRAY, width=3, dash="dash"))
    if n > 0:
        lik = stats.beta(k + 1, n - k + 1).pdf(x)
        fig.add_scatter(x=x, y=lik, name="Likelihood (rescaled)", line=dict(color=BLUE, width=2, dash="dot"))
    fig.add_scatter(x=x, y=postd.pdf(x), name="Posterior", line=dict(color=ORANGE, width=4),
                    fill="tozeroy", fillcolor="rgba(249,115,22,.15)")
    lo90, hi90 = postd.ppf([0.05, 0.95])
    fig.add_vrect(x0=lo90, x1=hi90, fillcolor="rgba(249,115,22,.08)", line_width=0,
                  annotation_text="90% credible interval", annotation_position="top left")
    style(fig, 400, "Beliefs about the PD", xaxis_title="PD θ", xaxis_tickformat=".1%", yaxis_title="density")
    with c2:
        show(fig)
    w = n / (a + b + n)
    m = st.columns(4)
    m[0].metric("Prior mean", f"{a / (a + b):.2%}")
    m[1].metric("Observed rate k/n", f"{k / n:.2%}" if n else "–")
    m[2].metric("Posterior mean", f"{(a + k) / (a + b + n):.2%}")
    m[3].metric("90% credible interval", f"{lo90:.2%} – {hi90:.2%}")
    st.latex(rf"\text{{posterior mean}} = \underbrace{{{w:.2f}}}_{{\text{{weight on data}}}} \times "
             rf"\frac{{k}}{{n}} + \underbrace{{{1 - w:.2f}}}_{{\text{{weight on prior}}}} \times "
             rf"\frac{{\alpha}}{{\alpha+\beta}}")
    key_idea("The posterior mean is a weighted average of the prior mean and the observed rate. The weight on "
             "the data is n / (α + β + n), so with little data the prior dominates and with lots of data the "
             "data wins. Try a strong prior (large α + β) and see how much data it takes to move it.")

    section(2, "Learning year by year")
    st.markdown("""
Bayesian updating is sequential: today's posterior is tomorrow's prior. Pick a 'true' PD that the model does
not know, then reveal one year of data at a time. Each curve is the posterior after another year; watch it
narrow and drift towards the truth. It uses the prior you set above.
""")
    c1, c2 = st.columns([1, 2.4])
    with c1:
        true_pd = st.slider("Hidden true PD (%)", 0.2, 15.0, 4.0, 0.2) / 100
        per_year = st.slider("Loans per year", 10, 1000, 150, 10)
        ss = st.session_state
        key = (true_pd, per_year)
        if ss.get("bayes_seq_key") != key:
            ss.bayes_seq, ss.bayes_seq_key = [], key
        if st.button("Observe one more year", use_container_width=True):
            ss.bayes_seq.append(int(np.random.default_rng().binomial(per_year, true_pd)))
        if st.button("Start over", use_container_width=True):
            ss.bayes_seq = []
        years = ss.bayes_seq
        st.write(f"Defaults by year: {years if years else 'none yet'}")
    with c2:
        fig = go.Figure()
        curves = [(a, b)]
        aa, bb = a, b
        for d in years:
            aa, bb = aa + d, bb + per_year - d
            curves.append((aa, bb))
        hi = min(1.0, max(stats.beta(*c).ppf(0.999) for c in curves))
        x = np.linspace(1e-5, max(hi, true_pd * 1.5), 600)
        for i, (ca, cb) in enumerate(curves):
            last = i == len(curves) - 1
            fig.add_scatter(x=x, y=stats.beta(ca, cb).pdf(x), name="Prior" if i == 0 else f"After year {i}",
                            line=dict(color=ORANGE if last else PURPLE, width=4 if last else 1.5),
                            opacity=1 if last else 0.25 + 0.5 * i / max(len(curves), 1), showlegend=last or i == 0)
        fig.add_vline(x=true_pd, line_color=GREEN, line_dash="dash", annotation_text="hidden truth")
        style(fig, 380, f"Posterior after {len(years)} year(s)", xaxis_tickformat=".1%", xaxis_title="PD θ")
        show(fig)

    section(3, "Why this matters for low-default portfolios")
    st.markdown("""
Sovereigns, banks and large corporates rarely default. With 0 defaults in 200 loans, the plain estimate
$k/n$ is 0%, which no one would believe or be allowed to use. A Bayesian posterior stays positive and comes
with an honest range. Set k = 0 in section 1 to see it.
""")
    risk_note("Regulators require a margin of conservatism on PDs estimated from thin data. Bayesian "
              "posteriors, and the closely related 'most prudent estimation' approach of Pluto and Tasche, are "
              "common ways to justify it.")
    caveat("The prior is a modelling choice and it can drive the result when data is scarce. Always show how "
           "the answer changes under a few reasonable priors.")
