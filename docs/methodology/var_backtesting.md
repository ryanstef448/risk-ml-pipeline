# VaR backtesting

## Out-of-sample procedure
For every day in the test period each method forecasts VaR using only returns available up to
the previous day, from a rolling 500-day estimation window. The forecast is compared with the
return realised that day. A day where the loss exceeds the VaR forecast is called an exception
(also called a breach or violation). A well-calibrated 99% VaR model should have exceptions on
about 1% of days, and those exceptions should be spread out rather than clustered.

## Kupiec proportion-of-failures test
The Kupiec POF test checks unconditional coverage: whether the observed exception rate is
consistent with the expected rate (5% for 95% VaR, 1% for 99% VaR). It is a likelihood-ratio test
with a chi-squared distribution with 1 degree of freedom. A p-value below 0.05 rejects the model
for having too many or too few exceptions.

## Christoffersen independence test
The Christoffersen test checks whether exceptions are independent over time. If an exception
today makes an exception tomorrow more likely, exceptions cluster, which means the model is slow
to react when volatility rises. It is a likelihood-ratio test on the transition probabilities of
the exception sequence (chi-squared, 1 degree of freedom).

## Conditional coverage
Conditional coverage combines the Kupiec and Christoffersen statistics into one joint test
(chi-squared, 2 degrees of freedom). In this project a method passes the backtest when neither
the Kupiec test nor the conditional coverage test rejects at the 5% level.

## Quantile loss
Among methods, the quantile (pinball) loss ranks forecast quality: it penalises exceptions and
also penalises VaR forecasts that are needlessly conservative. A lower quantile loss means a
better balance of safety and capital efficiency.

## Basel traffic light
Regulators count 99% VaR exceptions over the last 250 trading days: 0 to 4 exceptions is the
green zone, 5 to 9 the yellow zone (capital add-on) and 10 or more the red zone (model presumed
inaccurate).

## Methods compared
Historical, parametric normal, EWMA normal, filtered historical simulation and
regime-conditional VaR are backtested on identical days. Methods that adapt to volatility (EWMA
and filtered historical simulation) usually produce fewer clustered exceptions than
equal-weighted historical or parametric windows.
