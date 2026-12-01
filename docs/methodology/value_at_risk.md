# Value at Risk (VaR)

## Definition
Value at Risk is the loss threshold that should not be exceeded on a given fraction of days.
A 1-day 95% VaR of 1.20% means that on 95% of trading days the portfolio is expected to lose
less than 1.20% of its value, and on the remaining 5% of days the loss is expected to be larger.
VaR says nothing about how large the loss is on those bad days; Expected Shortfall answers that.

## Sign convention used in this project
VaR and Expected Shortfall are reported as positive loss fractions of portfolio value over a
1-day horizon. The Power BI table portfolio_risk_summary keeps the older negative-return
convention (a VaR of 1.20% is stored there as -0.0120) for dashboard compatibility.

## Portfolio returns
The portfolio is held at fixed target weights and rebalanced daily. Its daily return is the
weighted sum of the assets' simple (arithmetic) returns. Log returns are not used for portfolio
aggregation because log returns do not add up across assets.

## Historical VaR
Historical VaR is the empirical quantile of past portfolio returns. For 95% VaR the 5th
percentile of daily returns is taken and its sign flipped. It makes no distributional
assumption and captures fat tails present in the sample, but it reacts slowly when volatility
changes because every day in the window has equal weight.

## Parametric (normal) VaR
Parametric VaR assumes returns are normally distributed with the sample mean and standard
deviation: VaR = -(mean + z x sigma), where z is the normal quantile (-1.645 at 95%, -2.326 at
99%). It is simple but underestimates extreme losses because real returns have fatter tails
than the normal distribution.

## EWMA (RiskMetrics) VaR
EWMA VaR replaces the equally weighted standard deviation with an exponentially weighted one:
sigma squared today = lambda x sigma squared yesterday + (1 - lambda) x yesterday's return
squared, with lambda = 0.94. Recent days matter more, so the estimate adapts quickly when
markets become volatile. It still assumes normally distributed shocks.

## Filtered historical simulation (FHS)
Filtered historical simulation combines EWMA's responsiveness with historical VaR's fat tails.
Each past return is divided by the EWMA volatility forecast for that day to get a standardised
shock. VaR is the empirical quantile of those standardised shocks multiplied by today's EWMA
volatility forecast.

## Monte Carlo VaR
Monte Carlo VaR simulates 50,000 portfolio outcomes from a multivariate Student-t distribution
(5 degrees of freedom) whose mean and covariance match the historical asset returns. The
Student-t has fatter tails than the normal distribution. VaR is the quantile of the simulated
portfolio returns.

## Regime-conditional VaR
Regime-conditional VaR uses only the past returns observed in the same market regime as
yesterday's regime label. It requires at least 60 same-regime observations in the window,
otherwise it falls back to the unconditional historical window.
