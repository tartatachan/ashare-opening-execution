# A common holding interval for signal ranking and portfolio formation

The original factor screen used a one-session open-to-open label. Monthly portfolios could not be interpreted using that horizon. This follow-up reuses the exact monthly decision query in the portfolio code. It was designed after reviewing the original development results. All decision, entry and exit dates fall in the Shanghai/Shenzhen development sample ending December 2012.

At the first session close of the month, the common decision universe requires a verified band on the decision date and 20 consecutive session returns within a single price segment. Reversal is one minus the compounded gross return, low volatility is minus sample return volatility, and Amihud is the mean of absolute daily return divided by traded yuan. All three scores use information available at that close. The next session's adjusted open is the entry. The next monthly decision's following adjusted open is the exit. The final December target cannot supply a full interval before the development cutoff. This leaves 34 complete periods from 35 targets.

A valid return requires positive prices and adjustment factors at both endpoints, traded observations and an unchanged price segment. The paper group contains every labelable decision-universe name. The pass group further requires a known entry band and an open away from either limit. Exit limit hits with a valid quoted open remain labelable. The pass group is an ex-post diagnostic. RankIC is the within-month Spearman correlation, with average ranks for ties and equal weights across months. The three-month circular block bootstrap uses 10,000 paired draws and seed 20261210. The CSV reports both nominal 95% intervals and Bonferroni intervals across the three signals within each contrast. With only 34 months, those intervals are approximate.

| Signal | All labeled names | Entry passed | Entry passed minus all, three-signal interval |
|---|---:|---:|---|
| Reversal | 0.0740 | 0.0733 | −0.000637 [−0.001542, +0.0000004] |
| Low volatility | 0.0586 | 0.0584 | −0.000122 [−0.000509, +0.000310] |
| Amihud illiquidity | 0.0928 | 0.0924 | −0.000475 [−0.001522, +0.000276] |

Across 53,565 name-months, 52,151 had both prices. Of these, 52,080 passed entry, 70 hit a known boundary and 1 had unknown entry status. This small affected share conditions what the rank comparison can reveal. Missing returns (including suspensions and unavailable endpoints) stay missing. An opening price for ranking does not establish an executable exit. Amihud has the largest point estimate; relative superiority and size-neutral alpha have not been tested. The historical portfolio uses the same scheduled auction times but its holdings also reflect past unfilled orders, available cash, trading costs and unresolved assets.

[Per-month counts and ranks](monthly_results/months.csv) · [All contrasts and intervals](monthly_results/metrics.csv) · [Research code](monthly_alignment.py)

With the licensed updated panel locally available, run `python -m signal_development.monthly_alignment --panel data/execution_panel.parquet`. The public offline check independently rebuilds the mean ranks and intervals from the released monthly rank series.
