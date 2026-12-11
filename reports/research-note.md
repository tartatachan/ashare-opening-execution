# What does a price-limit rejection cost at the next open?

A signal ranked at the close can select a stock whose opening print is observable but whose order the execution model rejects. How much does this change the value of the intended basket? We studied Shanghai and Shenzhen stocks using 34 monthly holding periods, with signals formed from February 2010 through November 2012. We kept the all-A-share strategy holdout sealed.

## Paired opening orders

At the first trading-day close each month, we ranked eligible stocks on one of three trailing 20-session signals and allocated CNY 1 million to the top decile. Two accounts submitted the same stock list and quantities at the next opening. The strict account rejected orders at either published price limit, in either direction. The relaxed account could trade those orders at the opening print. Both accounts applied the same cash constraints and costs. Suspensions, missing prices and unknown limits blocked both. This is a price-taking scenario. Daily quotes do not reveal the auction queue or the quantity available at that price.

At the following monthly rebalance opening, we marked the inventories and compared wealth. An unpriced holding shared in exactly the same adjusted quantity cancels from the difference. An unpriced difference in inventory leaves the month unresolved. We reset capital for each monthly pair. The reported spread is in basis points of that month's starting capital. [Monthly fill counts and marks](../counterfactual/results/development_months.csv)

| Signal | Months with identifiable spread | Mean relaxed minus strict (bp) | Median (bp) | Three-signal adjusted interval (bp) |
| --- | ---: | ---: | ---: | ---: |
| 20-session reversal | 34 / 34 | +3.11 | 0.00 | [0.00, 11.21] |
| Low volatility | 31 / 34 | 0.00 | 0.00 | [0.00, 0.00] |
| Illiquidity | 32 / 34 | +5.71 | 0.00 | [−0.08, 17.13] |

The illiquidity mean came from five gains, two losses and 25 ties. One month contributed +135.10 bp. Its nominal 95% interval was [+0.23, +14.51] bp. Adjusting for the three signals brought the lower endpoint below zero. Each of 10,000 bootstrap draws sampled circular blocks of three consecutive months. Both accounts had the same sampled months, and unresolved months retained their calendar positions. The estimates describe the identifiable months. [Estimates and intervals](../counterfactual/results/development_summary.csv)

A separate fee check kept the strict account's fills unchanged. Applying a CNY 5 minimum commission added an average CNY 528.77 per illiquidity basket across all 34 months. Six baskets would have required more cash than was available. Their realized returns under that floor would require sizing the orders again. [Monthly fee shortfalls](../counterfactual/results/development_months.csv)

## Signal ranking and opening risk

**Cross-sectional ranking.** We aligned entry and exit prices to the same monthly holding interval as the baskets. Among 53,565 stock-months, 52,151 had valid endpoint prices and 52,080 also passed the entry rule. The mean monthly rank correlation for illiquidity was 0.09285 across priced names and 0.09237 among names passing entry. The paired difference was −0.00048 (three-signal interval −0.00152 to +0.00028). The passing group uses information first observed at the open. An observed exit price suffices for this ranking diagnostic, even when liquidation at that price is uncertain. [Monthly counts](../signal_development/monthly_results/months.csv) · [Rank correlations](../signal_development/monthly_results/metrics.csv)

**Opening-limit prediction.** We fit a six-feature logistic regression on 2010 data and calibrated its intercept in 2011. Its target was a verified print at either published limit at the next open. Among 442,793 eligible stock-days in 2012, there were 1,131 hits. Log loss was 0.00907, versus 0.01211 for the prespecified close-limit flag baseline. The paired difference was −0.00303 (95% interval −0.00536 to −0.00157, resampling 20-date blocks). A stronger four-cell baseline, added after the first comparison, used both the current opening and closing flags. Its average precision was 0.306 versus 0.536 for logistic regression. These scores measure the predictability of opening conditions. The fixed-order experiment above used the observed opening rule and did not trade on model probabilities. [Classification metrics](../execution_ml/results/metrics.csv) · [Paired losses](../execution_ml/results/paired.json)

## Scope and reproduction

The 2012 classifier evaluation was chronological. The monthly protocols were developed on the 2010–2012 sample. The study therefore supports claims about execution mechanics and conditional prediction on these data. Market-wide strategy profitability, including exchange coverage, delisting settlements and auction capacity, remains open.

For this release we reran the classifier, its same-year coverage transfer, monthly rankings and paired order experiment on the two private research panels. All ten result files matched their archived counterparts byte for byte. The public repository ships the aggregate outputs and a synthetic ledger fixture. [Reproduction instructions](../REPRODUCE.md)
