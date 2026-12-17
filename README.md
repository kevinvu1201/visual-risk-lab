# Visual Risk Lab

Offline, interactive lessons in probability, statistics and machine learning, with a credit-risk angle.
Each lesson is one scrolling page: a written explanation, numbered sections, and charts you control with
sliders and buttons.

## Run it

Double-click `run_app.bat`, or from this folder:

```
python -m streamlit run app.py
```

It opens at http://localhost:8501. No internet connection is needed.

Requires: Python 3.10+, `streamlit`, `plotly`, `numpy`, `scipy`, `scikit-learn`, `pandas`
(all included in Anaconda).

## On a tablet or phone (no PC needed)

`docs/index.html` is the same app packed into one web page. It runs Python inside the browser
(stlite + Pyodide), so it works on Android, iPad or any modern browser.

- The first load downloads about 40 MB (Python, scipy, scikit-learn) and takes 30–60 seconds; after that
  the browser caches it and starts faster.
- After you change any lesson, rebuild it with `python build_web.py`.
- Live site: **https://kevinvu1201.github.io/visual-risk-lab/**. On the tablet, open it in Chrome and use
  the menu's "Add to Home screen" to get an app icon.
- It is served by GitHub Pages from the `docs/` folder of the `main` branch. To update it: run
  `python build_web.py`, then commit and push; the site refreshes within a minute or two.
- To try it on your PC: `python -m http.server 8520 --directory docs`, then open http://localhost:8520.

## Lessons

| Section | Lesson | What you can play with |
|---|---|---|
| Probability & statistics | Chance & expectation | Coin flips and law of large numbers, loaded die, portfolio loss simulation with correlation |
| | Distributions | 11 distributions: PMF/PDF/CDF, probability of a range, random samples |
| | Central limit theorem | Sample means from skewed / discrete / bimodal populations |
| | Estimation & testing | Sampling distribution of a default rate, 100 confidence intervals, binomial PD backtest |
| Bayesian thinking | Conditional probability & Bayes | Area (mosaic) diagram, 1,000-borrower dot grid, base-rate effect, odds form |
| | Bayesian inference | Beta prior × binomial likelihood, year-by-year updating, low-default portfolios |
| Regression | Linear regression | Fit by hand, residual squares, SSE surface, R², correlation, leverage |
| Machine learning | Logistic regression | Sigmoid, log-loss, fit by hand, decision boundary & cut-off, confusion matrix, ROC/AUC/Gini, calibration, odds ratios |
| | Decision trees | Region map + tree diagram, Gini/entropy split search, overfitting curve |
| | Random forests | Bootstrap trees, forest map, accuracy vs number of trees, OOB, impurity vs permutation importance |
| Markov chains | Markov chains | Animated state diagram, convergence, editable 3-state chain, matrix powers, stationary distribution |
| | Rating migration | Editable migration matrix, simulated rating paths, multi-year PDs, cumulative & marginal PD curves |
| Dimension reduction | PCA | Rotating projection line, eigenvectors, 3-D → 2-D, yield-curve level/slope/curvature |

All data is simulated; the rating matrix is illustrative, not agency data.

## Files

- `app.py`: navigation and home page
- `common.py`: shared styling and chart helpers
- `lessons/`: one module per topic (`probability`, `bayes`, `regression`, `ml`, `markov`, `pca`)
