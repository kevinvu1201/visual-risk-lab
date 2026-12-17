"""Machine-learning lessons: logistic regression, decision trees, random forests."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from common import (BLUE, GRAY, GREEN, ORANGE, PURPLE, RED, blend, caveat, header, key_idea, reseed, risk_note,
                    section, setup, show, style, two_class_scatter)


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ======================================================================================
# Data
# ======================================================================================
@st.cache_data
def credit_scores(n=1000, seed=3):
    r = np.random.default_rng(seed)
    score = r.normal(660, 70, n).clip(420, 850)
    dti = r.uniform(5, 55, n)
    z = -2.3 - 2.2 * (score - 660) / 100 + 0.6 * (dti - 30) / 10
    y = (r.random(n) < _sigmoid(z)).astype(int)
    return score, dti, y


@st.cache_data
def credit_2d(n=400, seed=7, noise=0.08):
    r = np.random.default_rng(seed)
    util = r.uniform(0, 100, n)
    dti = r.uniform(0, 60, n)
    risky = ((util > 65) & (dti > 30)) | (util > 88) | ((dti > 50) & (util > 35))
    flip = r.random(n) < noise
    y = np.where(flip, ~risky, risky).astype(int)
    return np.column_stack([util, dti]), y


FEAT2 = ["Credit utilisation (%)", "Debt-to-income (%)"]
SHORT2 = ["util", "DTI"]


@st.cache_data
def credit_multi(n=2000, seed=11):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "utilisation": r.uniform(0, 100, n),
        "debt_to_income": r.uniform(0, 60, n),
        "recent_inquiries": r.poisson(1.5, n),
        "months_on_book": r.uniform(6, 240, n),
        "customer_id_digits": r.random(n),  # pure noise with many unique values
        "region": r.integers(0, 4, n),  # pure noise with few values
    })
    z = (-2.6 + 0.035 * (df.utilisation - 50) + 0.05 * (df.debt_to_income - 30) + 0.35 * df.recent_inquiries
         - 0.006 * (df.months_on_book - 120))
    y = (r.random(n) < _sigmoid(z)).astype(int)
    return df, y


# ======================================================================================
# Plot helpers
# ======================================================================================
def region_figure(proba, X, y, height=420, title=None, res=160, boundary=0.5, showlegend=True, smooth=False,
                  xr=(0, 100), yr=(0, 60), names=FEAT2):
    gx = np.linspace(*xr, res)
    gy = np.linspace(*yr, res)
    GX, GY = np.meshgrid(gx, gy)
    Z = proba(np.column_stack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
    fig = go.Figure()
    fig.add_trace(go.Heatmap(x=gx, y=gy, z=Z, zmin=0, zmax=1, showscale=False, zsmooth="best" if smooth else False,
                             colorscale=[[0, "rgba(59,130,246,.30)"], [boundary, "rgba(240,240,240,.15)"],
                                         [1, "rgba(249,115,22,.40)"]],
                             hovertemplate="P(default) = %{z:.2f}<extra></extra>"))
    fig.add_trace(go.Contour(x=gx, y=gy, z=Z, showscale=False, contours=dict(start=boundary, end=boundary,
                             size=1, coloring="lines"), line=dict(color="#334155", width=2), hoverinfo="skip"))
    two_class_scatter(fig, X, y, showlegend=showlegend)
    style(fig, height, title, xaxis=dict(range=list(xr), title=names[0]), yaxis=dict(range=list(yr),
          title=names[1]))
    return fig


def tree_figure(clf, names=SHORT2, height=420):
    t = clf.tree_
    pos, counter = {}, [0]

    def walk(node, depth):
        if t.children_left[node] == -1:
            pos[node] = (counter[0], -depth)
            counter[0] += 1
            return
        walk(t.children_left[node], depth + 1)
        walk(t.children_right[node], depth + 1)
        pos[node] = ((pos[t.children_left[node]][0] + pos[t.children_right[node]][0]) / 2, -depth)

    walk(0, 0)
    fig = go.Figure()
    ex, ey = [], []
    for node, (x, y) in pos.items():
        for side, child in (("yes", t.children_left[node]), ("no", t.children_right[node])):
            if child != -1:
                cx, cy = pos[child]
                ex += [x, cx, None]
                ey += [y, cy, None]
                if node == 0:
                    fig.add_annotation(x=(x + cx) / 2, y=(y + cy) / 2, text=side, showarrow=False,
                                       font=dict(size=11, color=GRAY), bgcolor="rgba(255,255,255,.7)")
    fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color=GRAY, width=1.5), hoverinfo="skip")
    for node, (x, y) in pos.items():
        v = t.value[node][0]
        frac = v[1] / v.sum()
        nsamp = t.n_node_samples[node]
        compact = counter[0] > 8
        if t.children_left[node] == -1:
            txt = f"<b>{frac:.0%}</b><br>n={nsamp}" if compact else f"<b>{frac:.0%}</b> default<br>n={nsamp}"
        elif compact:
            txt = f"<b>{names[t.feature[node]]}≤{t.threshold[node]:.0f}</b>"
        else:
            txt = f"<b>{names[t.feature[node]]} ≤ {t.threshold[node]:.1f}</b><br>{frac:.0%} def · n={nsamp}"
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False, bgcolor=blend(frac), bordercolor="#64748b",
                           borderpad=5, font=dict(size=12, color="#0f172a"))
    style(fig, height, None, showlegend=False, xaxis=dict(visible=False, range=[-0.7, counter[0] - 0.3]),
          yaxis=dict(visible=False, range=[min(p[1] for p in pos.values()) - 0.5, 0.5]))
    return fig


# ======================================================================================
# Logistic regression
# ======================================================================================
def logistic():
    setup()
    header("Machine learning · Lesson 1", "Logistic regression",
           "Logistic regression predicts the probability that something happens: here, that a borrower defaults "
           "within a year. It is the workhorse of credit scoring because it is simple, stable and every "
           "coefficient has a clear meaning.")
    score, dti, y = credit_scores()
    xs = (score - 660) / 100

    # ---- 1
    section(1, "Why not just use a straight line?")
    st.markdown("""
Each dot is a past borrower: their credit score on the x-axis, and whether they defaulted (1) or repaid (0) on
the y-axis (with a little vertical jitter so the dots don't sit on top of each other). We want a model that
outputs **P(default)** for any score.

A linear regression line (grey) is the obvious first try, but it is a bad fit for probabilities: it shoots
below 0 for good scores and would go above 1 for bad ones, and it treats the relationship as constant
everywhere. What we need is an S-shaped curve that stays between 0 and 1 (orange).
""")
    jitter = np.random.default_rng(0).uniform(-0.04, 0.04, len(y))
    lin = np.polyfit(score, y, 1)
    lr1 = LogisticRegression(penalty=None).fit(xs.reshape(-1, 1), y)
    grid = np.linspace(420, 850, 300)
    fig = go.Figure()
    fig.add_scatter(x=score, y=y + jitter, mode="markers", name="Borrowers",
                    marker=dict(color=np.where(y == 1, ORANGE, BLUE), size=5, opacity=0.5))
    fig.add_scatter(x=grid, y=np.polyval(lin, grid), name="Linear regression", line=dict(color=GRAY, width=3))
    fig.add_scatter(x=grid, y=lr1.predict_proba(((grid - 660) / 100).reshape(-1, 1))[:, 1],
                    name="Logistic regression", line=dict(color=ORANGE, width=4))
    fig.add_hrect(y0=-0.3, y1=0, fillcolor="rgba(220,38,38,.07)", line_width=0)
    style(fig, 380, None, xaxis_title="Credit score", yaxis_title="Defaulted?  /  P(default)",
          yaxis_range=[-0.25, 1.1])
    show(fig)

    # ---- 2
    section(2, "The sigmoid: from any number to a probability")
    st.markdown("""
Logistic regression still builds a straight-line score $z = \\beta_0 + \\beta_1 x_1 + \\dots$, which can be any
number from −∞ to +∞. It then squashes $z$ into (0, 1) with the **sigmoid** (logistic) function:
""")
    st.latex(r"p = \sigma(z) = \frac{1}{1 + e^{-z}} \qquad\Longleftrightarrow\qquad "
             r"z = \ln\frac{p}{1-p} \;\;(\text{the log-odds})")
    c1, c2 = st.columns([1, 2])
    with c1:
        z0 = st.slider("Linear score z", -8.0, 8.0, -2.0, 0.1)
        p0 = _sigmoid(z0)
        st.metric("Probability p = σ(z)", f"{p0:.3f}")
        st.metric("Odds p / (1 − p)", f"{p0 / (1 - p0):.3f}")
        st.caption("Adding 1 to z multiplies the odds by e ≈ 2.72, wherever you start.")
    with c2:
        zz = np.linspace(-8, 8, 400)
        fig = go.Figure(go.Scatter(x=zz, y=_sigmoid(zz), line=dict(color=ORANGE, width=4)))
        fig.add_scatter(x=[z0, z0, -8], y=[0, p0, p0], mode="lines", line=dict(color=GRAY, dash="dot"))
        fig.add_scatter(x=[z0], y=[p0], mode="markers", marker=dict(size=14, color=ORANGE,
                                                                    line=dict(color="white", width=2)))
        style(fig, 300, None, showlegend=False, xaxis_title="z (log-odds)", yaxis_title="p")
        show(fig)
    key_idea("Logistic regression is <b>linear in the log-odds</b>. That is why it is so interpretable: each "
             "variable adds a fixed amount to the log-odds, i.e. multiplies the odds by a fixed factor.")

    # ---- 3
    section(3, "Fitting: maximum likelihood and log-loss")
    st.markdown("""
How do we pick $\\beta_0$ and $\\beta_1$? We choose the values that make the observed outcomes most probable,
which is **maximum likelihood**. In practice we minimise its negative logarithm, the **log-loss**
(cross-entropy), averaged over borrowers:
""")
    st.latex(r"\text{LogLoss} = -\frac{1}{n}\sum_{i=1}^n \Big[ y_i \ln p_i + (1-y_i)\ln(1-p_i) \Big]")
    st.markdown("""
A defaulter who was given a low PD costs a lot ($-\\ln p$ explodes as $p \\to 0$), and a confident correct
prediction costs almost nothing. Unlike least squares there is no closed form, so a computer finds the minimum
iteratively. Try it yourself: the model below uses $x$ = (score − 660) / 100.
""")
    c1, c2 = st.columns([1, 2])
    b0_hat, b1_hat = float(lr1.intercept_[0]), float(lr1.coef_[0, 0])

    def logloss(b0, b1):
        p = np.clip(_sigmoid(b0 + b1 * xs), 1e-12, 1 - 1e-12)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    with c1:
        b0 = st.slider("β₀ (intercept)", -5.0, 2.0, -1.0, 0.05)
        b1 = st.slider("β₁ (per 100 score points)", -5.0, 2.0, 0.0, 0.05)
        reveal = st.checkbox("Reveal maximum-likelihood fit")
        st.metric("Your log-loss", f"{logloss(b0, b1):.4f}",
                  delta=f"{logloss(b0, b1) - logloss(b0_hat, b1_hat):+.4f} vs best", delta_color="inverse")
        if reveal:
            st.metric("Best log-loss", f"{logloss(b0_hat, b1_hat):.4f}")
            st.caption(f"β₀ = {b0_hat:.2f}, β₁ = {b1_hat:.2f}")
    with c2:
        fig = go.Figure()
        fig.add_scatter(x=score, y=y + jitter, mode="markers", name="Borrowers",
                        marker=dict(color=np.where(y == 1, ORANGE, BLUE), size=5, opacity=0.45))
        gx = (grid - 660) / 100
        fig.add_scatter(x=grid, y=_sigmoid(b0 + b1 * gx), name="Your curve", line=dict(color=PURPLE, width=4))
        if reveal:
            fig.add_scatter(x=grid, y=_sigmoid(b0_hat + b1_hat * gx), name="Maximum likelihood",
                            line=dict(color=GREEN, width=3, dash="dash"))
        style(fig, 360, None, xaxis_title="Credit score", yaxis_title="P(default)", yaxis_range=[-0.08, 1.08])
        show(fig)
    pp = np.linspace(0.001, 0.999, 300)
    fig = go.Figure()
    fig.add_scatter(x=pp, y=-np.log(pp), name="Cost if borrower defaulted: −ln p", line=dict(color=ORANGE, width=3))
    fig.add_scatter(x=pp, y=-np.log(1 - pp), name="Cost if borrower repaid: −ln(1 − p)",
                    line=dict(color=BLUE, width=3))
    style(fig, 270, "Per-borrower cost of predicting PD = p", xaxis_title="predicted PD p", yaxis_range=[0, 5])
    show(fig)

    # ---- 4
    section(4, "Two variables, a decision boundary, and a cut-off")
    st.markdown("""
Real scorecards use many variables. With two, credit score and debt-to-income (DTI), we can draw the model.
The colour shows the predicted PD; the dark line is where it equals your **cut-off**. Because the log-odds are
linear, that boundary is always a straight line. Applicants above the cut-off are declined.

The model was fitted on 70% of the borrowers and is evaluated on the other 30% it has never seen.
""")
    X2 = np.column_stack([(score - 660) / 100, (dti - 30) / 10])
    Xtr, Xte, ytr, yte = train_test_split(X2, y, test_size=0.3, random_state=1, stratify=y)
    lr2 = LogisticRegression(penalty=None).fit(Xtr, ytr)
    pte = lr2.predict_proba(Xte)[:, 1]
    c1, c2 = st.columns([1, 2])
    with c1:
        cut = st.slider("Cut-off: decline if PD ≥", 0.02, 0.9, 0.20, 0.01)
        pred = (pte >= cut).astype(int)
        tp = int(((pred == 1) & (yte == 1)).sum())
        fp = int(((pred == 1) & (yte == 0)).sum())
        fn = int(((pred == 0) & (yte == 1)).sum())
        tn = int(((pred == 0) & (yte == 0)).sum())
        cm = go.Figure(go.Heatmap(z=[[tn, fp], [fn, tp]], x=["Approved", "Declined"], y=["Repaid", "Defaulted"],
                                  text=[[f"{tn}<br>correct", f"{fp}<br>lost good"], [f"{fn}<br>bad loan", f"{tp}<br>caught"]],
                                  texttemplate="%{text}", colorscale="Blues", showscale=False))
        style(cm, 230, "Test-set confusion matrix", yaxis=dict(autorange="reversed"))
        show(cm)
        m = st.columns(2)
        m[0].metric("Defaulters caught", f"{tp / max(tp + fn, 1):.0%}")
        m[1].metric("Good declined", f"{fp / max(fp + tn, 1):.0%}")
        st.caption("Caught = true-positive rate (recall). Good declined = false-positive rate.")
    with c2:
        def proba(G):
            return lr2.predict_proba(np.column_stack([(G[:, 0] - 660) / 100, (G[:, 1] - 30) / 10]))[:, 1]
        fig = region_figure(proba, np.column_stack([score, dti]), y, height=470, res=150, boundary=cut, smooth=True,
                            xr=(420, 850), yr=(5, 55), names=["Credit score", "Debt-to-income (%)"])
        show(fig)

    st.markdown("""
Every cut-off trades caught defaulters against declined good customers. The **ROC curve** shows that trade-off
for all cut-offs at once. The area under it (**AUC**) is the probability that a random defaulter gets a higher
PD than a random good borrower: 0.5 is a coin flip, 1.0 is perfect.
""")
    fpr, tpr, _ = roc_curve(yte, pte)
    a = auc(fpr, tpr)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_scatter(x=fpr, y=tpr, line=dict(color=ORANGE, width=3), name=f"Model (AUC = {a:.3f})",
                        fill="tozeroy", fillcolor="rgba(249,115,22,.1)")
        fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(color=GRAY, dash="dash"), name="Random")
        fig.add_scatter(x=[fp / max(fp + tn, 1)], y=[tp / max(tp + fn, 1)], mode="markers",
                        marker=dict(size=13, color=PURPLE), name="Your cut-off")
        style(fig, 360, "ROC curve (test set)", xaxis_title="False-positive rate",
              yaxis_title="True-positive rate")
        show(fig)
    with c2:
        allp = lr2.predict_proba(X2)[:, 1]
        bins = pd.qcut(allp, 8, labels=False, duplicates="drop")
        cal = pd.DataFrame({"p": allp, "y": y, "b": bins}).groupby("b").mean()
        fig = go.Figure()
        fig.add_scatter(x=[0, cal.p.max() * 1.1], y=[0, cal.p.max() * 1.1], line=dict(color=GRAY, dash="dash"),
                        name="Perfect calibration")
        fig.add_scatter(x=cal.p, y=cal.y, mode="markers+lines", marker=dict(size=10, color=BLUE),
                        name="Model buckets")
        style(fig, 360, "Calibration: predicted vs observed default rate", xaxis_title="mean predicted PD",
              yaxis_title="observed default rate", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        show(fig)
    risk_note(f"Credit teams usually quote the <b>Gini coefficient</b> = 2 × AUC − 1 (here {2 * a - 1:.2f}) "
              "for discriminatory power. Discrimination (ranking) and <b>calibration</b> (are the PD levels "
              "right?) are validated separately: a model can rank well but still predict PDs that are too low.")

    # ---- 5
    section(5, "Reading the coefficients")
    st.markdown("""
Each coefficient is the change in log-odds for a one-unit move in its variable, holding the others fixed.
Exponentiate it and you get an **odds ratio**: the factor by which the odds of default are multiplied.
""")
    coefs = pd.DataFrame({
        "Variable": ["Intercept", "Credit score (+100 points)", "DTI (+10 points)"],
        "Coefficient (log-odds)": np.r_[lr2.intercept_, lr2.coef_[0]].round(3),
        "Odds ratio": np.exp(np.r_[lr2.intercept_, lr2.coef_[0]]).round(3),
    })
    st.dataframe(coefs, hide_index=True, use_container_width=True)
    orr = np.exp(lr2.coef_[0])
    st.markdown(f"""
- 100 more score points multiply the odds of default by **{orr[0]:.2f}**, i.e. cut them by about
  **{1 - orr[0]:.0%}**.
- 10 more points of DTI multiply the odds by **{orr[1]:.2f}**.
""")
    risk_note("Traditional scorecards are exactly this model with the variables binned and the log-odds rescaled "
              "to points (for example '20 points to double the odds'). The <b>weight of evidence</b> "
              "transformation makes each bin's effect linear in the log-odds.")
    caveat("Logistic regression only draws straight boundaries in the variables you give it. Curved or "
           "interacting effects need transformed variables, or a model like a tree that finds them itself.")


# ======================================================================================
# Decision trees
# ======================================================================================
def _impurity(counts, crit):
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    if crit == "Gini":
        return 1 - (p ** 2).sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def trees():
    setup()
    header("Machine learning · Lesson 2", "Decision trees",
           "A decision tree makes predictions by asking a short series of yes/no questions, like a credit "
           "officer's checklist. It learns which questions to ask, and in what order, directly from data.")
    X, y = credit_2d()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    st.markdown("""
Our data: 400 past borrowers described by **credit utilisation** (how much of their credit limit they use)
and **debt-to-income**. Orange crosses defaulted. The pattern is not a straight line, so logistic regression
would struggle, but a few well-chosen questions can carve the space up nicely.
""")

    section(1, "Growing a tree")
    st.markdown("""
A tree starts with all borrowers in one group (the **root**). It finds the single question, such as
"is utilisation ≤ 64?", that best separates defaulters from non-defaulters, and splits the group in two. It
then repeats the process inside each new group. The final groups are **leaves**, and a leaf's prediction is
its default rate. Every split is a straight cut parallel to an axis, so the tree tiles the plane with
rectangles. Increase the depth to let it ask more questions.
""")
    depth = st.slider("Maximum depth (number of questions in a row)", 1, 8, 2)
    clf = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xtr, ytr)
    regions = region_figure(lambda G: clf.predict_proba(G)[:, 1], Xtr, ytr, height=440,
                            title="Regions the tree creates (training data)")
    if depth <= 2:
        c1, c2 = st.columns([1.1, 1])
        with c1:
            show(regions)
        with c2:
            st.markdown("<div class='ctitle'>The tree</div>", unsafe_allow_html=True)
            show(tree_figure(clf, height=440))
    else:
        show(regions)
        if depth <= 4:
            st.markdown("<div class='ctitle'>The tree</div>", unsafe_allow_html=True)
            show(tree_figure(clf, height=300 + 70 * depth))
        else:
            st.info("The tree diagram is hidden above depth 4 because it gets too wide to read. "
                    f"This tree has {clf.get_n_leaves()} leaves.")
    m = st.columns(3)
    m[0].metric("Leaves", clf.get_n_leaves())
    m[1].metric("Training accuracy", f"{clf.score(Xtr, ytr):.1%}")
    m[2].metric("Test accuracy (unseen data)", f"{clf.score(Xte, yte):.1%}")

    section(2, "How a split is chosen: impurity")
    st.markdown("""
A group is **pure** if everyone in it has the same outcome. **Impurity** measures how mixed a group is. With
$p_k$ the share of class $k$:
""")
    st.latex(r"\text{Gini} = 1 - \sum_k p_k^2 \qquad\qquad \text{Entropy} = -\sum_k p_k \log_2 p_k")
    st.markdown("""
Both are 0 for a pure group and largest for a 50/50 mix. For a candidate split, the tree computes the
impurity of each side and weights it by the side's size. It tries every threshold on every variable and
keeps the one with the **lowest weighted impurity** (the biggest *information gain*). Search for the best root
split yourself:
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        crit = st.radio("Impurity measure", ["Gini", "Entropy"], horizontal=True)
        f = st.radio("Split on", FEAT2, horizontal=False)
        j = FEAT2.index(f)
        lo, hi = (0.0, 100.0) if j == 0 else (0.0, 60.0)
        thr = st.slider("Threshold", lo, hi, (lo + hi) / 2, 0.5)
    xs = Xtr[:, j]

    def split_score(t):
        L, R = ytr[xs <= t], ytr[xs > t]
        cl = np.bincount(L, minlength=2)
        cr = np.bincount(R, minlength=2)
        n = len(ytr)
        return (len(L) * _impurity(cl, crit) + len(R) * _impurity(cr, crit)) / n, cl, cr

    cand = np.linspace(lo, hi, 241)
    curve = np.array([split_score(t)[0] for t in cand])
    best = cand[curve.argmin()]
    w, cl, cr = split_score(thr)
    parent = _impurity(np.bincount(ytr, minlength=2), crit)
    with c1:
        st.metric("Parent impurity", f"{parent:.3f}")
        st.metric("Weighted impurity after split", f"{w:.3f}", delta=f"{w - parent:+.3f}", delta_color="inverse")
        st.caption(f"Best threshold on this variable: {best:.1f}")
    with c2:
        fig = go.Figure()
        fig.add_scatter(x=cand, y=curve, line=dict(color=PURPLE, width=3), name="Weighted impurity")
        fig.add_vline(x=thr, line_color=ORANGE, annotation_text="your split")
        fig.add_scatter(x=[best], y=[curve.min()], mode="markers", marker=dict(symbol="star", size=16, color=GREEN),
                        name="Best split")
        style(fig, 250, f"{crit} impurity for every threshold on {f}", xaxis_title=f)
        show(fig)
        fig = go.Figure()
        fig.add_bar(x=["Left  (≤ threshold)", "Right (> threshold)"], y=[cl[0], cr[0]], name="Repaid",
                    marker_color=BLUE)
        fig.add_bar(x=["Left  (≤ threshold)", "Right (> threshold)"], y=[cl[1], cr[1]], name="Defaulted",
                    marker_color=ORANGE)
        style(fig, 230, f"Left impurity {_impurity(cl, crit):.3f} · right impurity {_impurity(cr, crit):.3f}",
              barmode="stack")
        show(fig)

    section(3, "Too deep: overfitting")
    st.markdown("""
Let a tree grow without limits and it will keep splitting until every leaf is pure, memorising the noise in
the training data, including borrowers who defaulted for reasons the data can't see. Training accuracy then
climbs towards 100% while accuracy on new borrowers gets *worse*. This is **overfitting**, and it is the
central problem of a single tree.
""")
    depths = np.arange(1, 16)
    tr, te = [], []
    for d in depths:
        m_ = DecisionTreeClassifier(max_depth=d, random_state=0).fit(Xtr, ytr)
        tr.append(m_.score(Xtr, ytr))
        te.append(m_.score(Xte, yte))
    fig = go.Figure()
    fig.add_scatter(x=depths, y=tr, name="Training accuracy", line=dict(color=BLUE, width=3))
    fig.add_scatter(x=depths, y=te, name="Test accuracy", line=dict(color=ORANGE, width=3))
    fig.add_vline(x=depth, line_dash="dot", line_color=GRAY, annotation_text="depth chosen above")
    style(fig, 320, None, xaxis_title="maximum depth", yaxis_tickformat=".0%")
    show(fig)
    key_idea("Depth (and similar limits such as a minimum number of borrowers per leaf) controls the "
             "<b>bias–variance trade-off</b>. Shallow trees are too simple (high bias); deep trees chase noise "
             "(high variance). The sweet spot is found by checking performance on data the tree hasn't seen.")
    caveat("Trees are <b>unstable</b>: change a few training points and the top split, and therefore the whole "
           "tree, can change. The next lesson turns that weakness into a strength.")
    risk_note("Trees are used in credit for segmentation (deciding which scorecard applies to which customers), "
              "for finding interactions to add to a logistic model, and as the building block of gradient "
              "boosting and random forests.")


# ======================================================================================
# Random forests
# ======================================================================================
@st.cache_data(show_spinner="Growing 300 trees…")
def _accuracy_by_trees(mf, min_leaf):
    X, y = credit_2d()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    big = RandomForestClassifier(n_estimators=300, max_features=mf, min_samples_leaf=min_leaf, random_state=0,
                                 n_jobs=1).fit(Xtr, ytr)
    per_tree = np.array([e.predict_proba(Xte)[:, 1] for e in big.estimators_])
    running = np.cumsum(per_tree, axis=0) / np.arange(1, 301)[:, None]
    acc = ((running >= 0.5).astype(int) == yte).mean(axis=1)
    single_acc = ((per_tree >= 0.5).astype(int) == yte).mean(axis=1)
    return acc, single_acc


@st.cache_data(show_spinner="Computing feature importance…")
def _importances():
    df, yy = credit_multi()
    Dtr, Dte, ytr2, yte2 = train_test_split(df, yy, test_size=0.3, random_state=0, stratify=yy)
    rf2 = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1, min_samples_leaf=3).fit(Dtr, ytr2)
    perm = permutation_importance(rf2, Dte, yte2, n_repeats=10, random_state=0, scoring="roc_auc", n_jobs=1)
    return pd.DataFrame({"variable": df.columns, "Impurity importance": rf2.feature_importances_,
                         "Permutation importance (AUC drop)": perm.importances_mean}).sort_values(
        "Impurity importance")


def forests():
    setup()
    header("Machine learning · Lesson 3", "Random forests",
           "One deep tree overfits and changes a lot if the data changes. A random forest grows hundreds of "
           "deliberately different trees and lets them vote. The individual mistakes mostly cancel out.")
    X, y = credit_2d()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

    section(1, "One dataset, many different trees")
    st.markdown("""
**Bootstrapping** means making a new training set by drawing borrowers from the original one *at random,
with replacement*. Some borrowers appear twice or more, and about 37% are left out. Below, three fully grown
trees are each trained on a different bootstrap sample. Same data, same algorithm, yet the regions differ
noticeably: that's the high variance of a single tree.
""")
    seed = reseed("rf_boot", "🎲 Draw three new bootstrap samples")
    cols = st.columns(3)
    r = np.random.default_rng(seed)
    for i, col in enumerate(cols):
        idx = r.integers(0, len(ytr), len(ytr))
        t = DecisionTreeClassifier(random_state=i).fit(Xtr[idx], ytr[idx])
        with col:
            fig = region_figure(lambda G: t.predict_proba(G)[:, 1], Xtr[idx], ytr[idx], height=300, res=120,
                                title=f"Tree {i + 1}: test acc {t.score(Xte, yte):.0%}", showlegend=False)
            fig.update_traces(marker_size=5, selector=dict(type="scatter"))
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            show(fig)

    section(2, "Two sources of randomness")
    st.markdown("""
A random forest adds randomness in two places so that its trees are as different from one another as
possible:

1. **Bagging** (*bootstrap aggregating*): every tree trains on its own bootstrap sample.
2. **Random features**: at every split, a tree may only consider a random subset of the variables
   (`max_features`). This stops every tree from using the same dominant variable at the top.

To predict, the forest **averages** the trees' predicted probabilities (or counts their votes). Averaging many
noisy but roughly unbiased estimates reduces the noise, much as averaging coin flips did in the probability
lesson.
""")
    c1, c2 = st.columns([1, 2])
    with c1:
        n_trees = st.slider("Number of trees", 1, 300, 50)
        mf = st.radio("Variables considered per split", [1, 2], index=0, horizontal=True,
                      help="With only 2 variables, 1 means a random one at each split")
        min_leaf = st.slider("Minimum borrowers per leaf", 1, 20, 1)
    rf = RandomForestClassifier(n_estimators=n_trees, max_features=mf, min_samples_leaf=min_leaf,
                                random_state=0, oob_score=n_trees >= 10, n_jobs=1).fit(Xtr, ytr)
    single = DecisionTreeClassifier(random_state=0, min_samples_leaf=min_leaf).fit(Xtr, ytr)
    with c1:
        st.metric("Single tree: test accuracy", f"{single.score(Xte, yte):.1%}")
        st.metric("Forest: test accuracy", f"{rf.score(Xte, yte):.1%}")
        if n_trees >= 10:
            st.metric("Out-of-bag accuracy", f"{rf.oob_score_:.1%}",
                      help="Each tree is scored on the borrowers its bootstrap sample left out: a free test set.")
    with c2:
        show(region_figure(lambda G: rf.predict_proba(G)[:, 1], Xtr, ytr, height=450, smooth=False,
                           title=f"Forest of {n_trees} trees: averaged P(default)"))
    key_idea("The forest's map has soft, graded colours where trees disagree and strong colours where they "
             "agree. Its boundary is smoother and less twitchy than any single tree's.")

    section(3, "More trees never hurts (much)")
    acc, single_acc = _accuracy_by_trees(mf, min_leaf)
    fig = go.Figure()
    fig.add_scatter(x=np.arange(1, 301), y=single_acc, mode="markers", marker=dict(color=GRAY, size=4),
                    name="Each individual tree")
    fig.add_scatter(x=np.arange(1, 301), y=acc, line=dict(color=ORANGE, width=3), name="Forest of the first k trees")
    style(fig, 330, "Test accuracy as trees are added", xaxis_title="number of trees", yaxis_tickformat=".0%")
    show(fig)
    st.markdown("Accuracy improves quickly over the first few dozen trees and then flattens. Unlike depth, "
                "adding trees does not cause overfitting; it just costs computing time.")

    section(4, "Which variables matter?")
    st.markdown("""
Forests are harder to read than a single tree, so we summarise them with **feature importance**. Here a forest
is trained on a richer dataset with six variables. Two of them are pure noise: a random `customer_id_digits`
(lots of unique values) and a random `region` (four values).

- **Impurity importance** adds up how much each variable reduced impurity across all splits.
- **Permutation importance** shuffles one variable on the test set and measures how much the model's AUC drops.
""")
    imp = _importances()
    c1, c2 = st.columns(2)
    for col, name, colr in ((c1, "Impurity importance", BLUE), (c2, "Permutation importance (AUC drop)", PURPLE)):
        with col:
            colors = [RED if v in ("customer_id_digits", "region") else colr for v in imp.variable]
            fig = go.Figure(go.Bar(x=imp[name], y=imp.variable, orientation="h", marker_color=colors))
            style(fig, 320, name, showlegend=False)
            show(fig)
    caveat("Impurity importance is biased towards variables with many distinct values: the random "
           "<code>customer_id_digits</code> gets real credit for splitting noise. Permutation importance on held-out "
           "data correctly shows it is worthless. Prefer permutation importance (or SHAP values) when explaining "
           "a model.")
    risk_note("Forests and gradient-boosted trees often beat logistic scorecards on raw accuracy, and are widely "
              "used as <b>challenger models</b> and for fraud and early-warning systems. For regulatory PD models "
              "banks usually still deploy logistic regression, because every coefficient can be explained to "
              "customers and supervisors.")
