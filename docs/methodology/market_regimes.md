# Market regime classification

## Purpose
Market regimes group trading days into calm, moderate and stressed environments so risk can be
measured separately in each. Portfolio risk in a high-volatility regime is typically two to
three times larger than in a calm regime, which a single full-history VaR number hides.

## Features
Regimes are detected on the benchmark (SPY) using four trailing features, all computed only
from data available up to that day:
- log of 21-day realised volatility (annualised), measuring the current turbulence level
- volatility ratio, 21-day volatility divided by 63-day volatility; above 1 means volatility is rising
- 21-day return, the one-month trend
- drawdown, the distance below the running peak
Daily returns are not used as a feature because day-to-day noise dominates the clusters.
Features are standardised (z-scored) before clustering so no feature dominates by scale.

## Model
K-Means clustering with k = 3. After each fit the clusters are ranked by the volatility of their
centre, so label 0 is always Low Volatility, 1 Moderate Volatility and 2 High Volatility / Tail
Risk. Without this ranking K-Means cluster numbers are arbitrary and change between fits.
Silhouette scores for k = 2 to 5 are reported; k = 2 separates the clusters slightly better,
but k = 3 is kept because a distinct moderate state is more useful for risk reporting.

## Walk-forward fitting (no look-ahead bias)
Fitting the clustering model on the full history and then labelling past days leaks future
information: the definition of "high volatility" in 2015 would depend on the 2020 crash. This
project fits the model walk-forward: the first labels require 504 trading days (about two years)
of training data, and the model is refit every 21 trading days on an expanding window. Each day
is labelled only by a model trained on data before it. The pipeline also measures how much the
naive in-sample approach would have changed the labels (the look-ahead disagreement rate).

## Limitations
Regimes are recognised with a lag: the features need several days of turbulence before a day is
classified as high volatility. K-Means draws hard boundaries, so the label can flip between
neighbouring regimes near the boundary. Regime labels describe the environment; on their own
they are not a reliable forecast of tomorrow's risk.
