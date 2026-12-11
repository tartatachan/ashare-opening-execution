# A-share signals at the opening auction

What happens to a stock signal when the orders reach the next opening auction? On the first trading day of each month, we rank Shanghai and Shenzhen stocks at the close. We follow each order through its attempted fill, fees, cash balance and valuation at the next rebalance.

## Same orders, two accounts

Each account starts a month with CNY 1 million and the same list of buy orders. One blocks execution at a known opening price limit. The other allows execution at that price. Both apply the same suspension, available-cash, commission and impact rules. The next monthly open supplies the mark. When a price is missing, the wealth difference can still be identified if both accounts hold the same quantity of that security.

Across 34 monthly illiquidity baskets, **32 wealth differences could be identified**. Relaxing the opening-limit rule added **5.71 basis points per identifiable basket on average**. The median was zero, and one month contributed +135.10 bp. The 95% interval adjusted for the three signals ran from −0.08 to +17.13 bp. [Monthly observations](counterfactual/results/development_months.csv) · [Paired estimates](counterfactual/results/development_summary.csv)

![Monthly change in marked wealth when otherwise identical orders may trade at the opening price limit. Two shaded months have an unpriced difference.](reports/monthly-opening-limit.png)

| Related question | Result on the development data |
|---|---|
| Does screening entries change the stock ranking? | The illiquidity signal’s mean monthly RankIC was 0.0928 among names with both prices and 0.0924 among names that passed the entry screen. [Rank results](signal_development/monthly_results/metrics.csv) |
| How sensitive are these orders to a minimum commission? | Applying a CNY 5 minimum to the same fills added CNY 528.77 per illiquidity basket on average. The extra fees would have exhausted available cash in 6 of 34 months. [Fee calculations](counterfactual/README.md) |
| Can the previous close flag a difficult opening? | In 2012, 1,131 of 442,793 evaluated stock-days opened at a price limit. A six-feature logistic model scored 0.536 average precision, versus 0.306 for the two-flag baseline. [Opening-risk results](execution_ml/results/metrics.csv) |

Historical results cover the 2010–2012 Shanghai/Shenzhen development period. The prospective all-A-share strategy holdout remains unopened. The offline demo uses 50 fictional stocks to reproduce order and cash mechanics. [English research note](reports/research-note.md) · [Run the study](REPRODUCE.md) · [Data sources](DATA_LICENSE.md)
