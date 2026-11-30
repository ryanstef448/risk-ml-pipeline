# Expected Shortfall (ES)

## Definition
Expected Shortfall, also called Conditional VaR (CVaR), is the average loss on the days when the
loss is worse than VaR. A 95% ES of 1.60% means that on the worst 5% of days the portfolio loses
1.60% on average. By construction ES is always greater than or equal to VaR at the same
confidence level.

## Why ES matters
VaR only tells you where the tail begins; ES tells you how deep the tail is. Two portfolios can
have the same VaR while one has much larger losses beyond it. ES is the risk measure used in the
Basel Fundamental Review of the Trading Book because it captures tail severity and is a coherent
risk measure (it rewards diversification), which VaR is not.

## How ES is calculated here
Historical ES is the mean of all daily portfolio returns at or below the historical VaR quantile,
with the sign flipped. Parametric normal ES is mean minus sigma x pdf(z) / alpha, where alpha is
1 minus the confidence level. ES is reported for the full history and for each market regime.

## Expected Shortfall contributions
The ES contribution of an asset is the asset's weighted average return on the portfolio's
tail days (the days at or beyond portfolio VaR), with the sign flipped. Contributions add up
exactly to portfolio ES (Euler allocation). They show where tail risk actually comes from,
which can differ sharply from capital weights: an equally weighted portfolio can get most of its
tail risk from its equity holdings, while long-duration Treasuries often contribute little or
even hedge equity sell-offs.
