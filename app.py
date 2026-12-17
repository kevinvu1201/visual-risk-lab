"""Visual Risk Lab: offline, interactive lessons in probability, statistics and machine learning.

Run with:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Visual Risk Lab", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")

from common import header, setup  # noqa: E402
from lessons import bayes, markov, ml, pca, probability, regression  # noqa: E402


def home():
    setup()
    header("Interactive, offline", "Visual Risk Lab",
           "Hands-on visual explanations of the probability, statistics and machine-learning ideas behind "
           "credit-risk work. Every lesson mixes a short written explanation with charts you can play with: "
           "move a slider, press a button, and watch the idea happen.")
    st.markdown("""
**How to use it.** Pick a lesson from the list below, or open the menu (›) at the top left. Each lesson is a single page that
scrolls from intuition to formulas, with numbered sections. Coloured boxes mark the **key idea**, the link to
**credit risk**, and common pitfalls (**watch out**). Everything runs on your own device.
""")
    groups = [
        ("Probability & statistics", "Start here. The language of uncertainty.", [
            (P["basics"], "Flip coins and roll dice to see the law of large numbers, then simulate a loan book's loss distribution."),
            (P["dist"], "Explore 11 distributions, their PMFs, PDFs and CDFs, and where each appears in risk."),
            (P["clt"], "Why averages turn into bell curves, and what that means for default rates."),
            (P["inf"], "Sampling distributions, confidence intervals, and the binomial test for PD backtesting."),
        ]),
        ("Bayesian thinking", "Updating beliefs with evidence.", [
            (P["cond"], "Conditional probability as areas and counts; the base-rate trap in early-warning signals."),
            (P["bayes"], "Beta priors and posteriors for a PD, and why they help with low-default portfolios."),
        ]),
        ("Regression", "Explaining one variable with another.", [
            (P["lin"], "Fit a line by hand, explore the error surface, R², correlation and leverage."),
        ]),
        ("Machine-learning models", "The models behind PD scorecards and their challengers.", [
            (P["logit"], "Sigmoid, log-odds, log-loss, decision boundaries, ROC/AUC/Gini, calibration, odds ratios."),
            (P["tree"], "How trees choose splits with Gini or entropy, and how they overfit."),
            (P["rf"], "Bootstrapping, random features, voting, out-of-bag error and feature importance."),
        ]),
        ("Markov chains", "Systems that hop between states.", [
            (P["markov"], "An animated chain, transition matrices, matrix powers and stationary distributions."),
            (P["mig"], "Rating migration matrices, multi-year and lifetime PD term structures."),
        ]),
        ("Dimension reduction", "Finding the few directions that matter.", [
            (P["pca"], "Projections, eigenvectors, 3-D to 2-D, and the level/slope/curvature yield-curve factors."),
        ]),
    ]
    for title, sub, items in groups:
        st.subheader(title)
        st.caption(sub)
        cols = st.columns(2)
        for i, (page, desc) in enumerate(items):
            with cols[i % 2].container(border=True):
                st.page_link(page)
                st.caption(desc)
    st.divider()
    st.caption("All explanations, examples and data in this app are original and synthetic (simulated), written "
               "for learning. The illustrative rating matrix is not real agency data. The format is inspired by "
               "interactive explainers such as Seeing Theory, MLU-Explain and Setosa's Explained Visually.")


P = {
    "basics": st.Page(probability.basics, title="Chance & expectation", icon="🎲", url_path="basics"),
    "dist": st.Page(probability.distributions, title="Distributions", icon="📈", url_path="distributions"),
    "clt": st.Page(probability.clt, title="Central limit theorem", icon="🔔", url_path="clt"),
    "inf": st.Page(probability.inference, title="Estimation & testing", icon="🎯", url_path="inference"),
    "cond": st.Page(bayes.conditional, title="Conditional probability & Bayes", icon="🔀", url_path="bayes-theorem"),
    "bayes": st.Page(bayes.bayesian_inference, title="Bayesian inference", icon="🧠", url_path="bayesian-inference"),
    "lin": st.Page(regression.linear, title="Linear regression", icon="📉", url_path="linear-regression"),
    "logit": st.Page(ml.logistic, title="Logistic regression", icon="〰️", url_path="logistic-regression"),
    "tree": st.Page(ml.trees, title="Decision trees", icon="🌳", url_path="decision-trees"),
    "rf": st.Page(ml.forests, title="Random forests", icon="🌲", url_path="random-forests"),
    "markov": st.Page(markov.markov_chains, title="Markov chains", icon="🔁", url_path="markov-chains"),
    "mig": st.Page(markov.rating_migration, title="Rating migration", icon="🏦", url_path="rating-migration"),
    "pca": st.Page(pca.pca, title="PCA", icon="🧭", url_path="pca"),
}
HOME = st.Page(home, title="Start here", icon="🏠", default=True)

nav = st.navigation({
    "": [HOME],
    "Probability & statistics": [P["basics"], P["dist"], P["clt"], P["inf"]],
    "Bayesian thinking": [P["cond"], P["bayes"]],
    "Regression": [P["lin"]],
    "Machine learning": [P["logit"], P["tree"], P["rf"]],
    "Markov chains": [P["markov"], P["mig"]],
    "Dimension reduction": [P["pca"]],
})
nav.run()

# Previous / next lesson buttons, so the lessons can be read in order without opening the menu.
ORDER = [HOME, *P.values()]
idx = next((i for i, p in enumerate(ORDER) if p.url_path == nav.url_path), None)
if idx is not None:
    st.divider()
    left, right = st.columns(2)
    if idx > 0:
        left.page_link(ORDER[idx - 1], label=f"← {ORDER[idx - 1].title}", use_container_width=True)
    if idx < len(ORDER) - 1:
        right.page_link(ORDER[idx + 1], label=f"Next: {ORDER[idx + 1].title} →", use_container_width=True)
