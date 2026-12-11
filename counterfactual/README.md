# What does an opening-limit rejection cost?

Attribution needs two copies of the same instruction. In a continuous strategy simulation, waiving a fee today changes tomorrow's cash, order sizes and sometimes holdings. The difference between two such simulations includes those later decisions.

Here the unit of comparison is one monthly basket with CNY 1 million in starting cash. The two accounts submit identical security names and requested quantities. In one account, a known upper or lower limit at the opening print blocks both directions. The other assumes that the same printed price can be traded without that block. Suspensions, unknown status, missing opens, lack of a valid adjustment and lack of cost history still prevent execution. The relaxed account is a hypothetical price-taking scenario.

Both sides use the original long-only ledger, the same square-root impact, a common proportional scale for cash-constrained buys, and the same fees. Orders expire at that opening. At the next scheduled opening, holdings are marked at observed prices in the original adjustment segment, without assuming an exit fill. Each month starts in cash again. This design isolates the effect on an entry basket and omits overlapping inventories, simultaneous exits and the reinvestment history of the continuous account.

## Identifying the spread when a price is missing

Let `u_R, u_S` denote the two terminal inventories in adjusted units. Measure the paired change in wealth from the cash difference plus the sum of `(u_R − u_S) × adjusted_open`. A missing opening print blocks either absolute valuation if that account holds the name. It blocks the paired spread only when the adjusted quantities differ. An unresolved gap in a held price path is recorded separately. No return is imputed for an unpriced difference.

The monthly rows contain the original number of periods, which differences can be measured, and which absolute portfolio levels can be measured. In the summary, mean strict/relaxed returns use months with both levels priced. The paired basis-point column uses all months with an identifiable difference. Their denominators can differ. An estimate conditional on observed prices need not describe the missing months.

The conditional mean uses circular blocks of three consecutive months, 10,000 replications and seed 20261210. Each draw selects the same months for the two legs and retains missing months in their original positions. Each replicate averages the identifiable differences it contains. The CSV reports nominal 95% and three-signal Bonferroni intervals and the number of empty replicates.

## Development observations

SH/SZ, February 2010 through November 2012 decision origins. A positive difference means that relaxing the entry block raised ending marked wealth. Returns are in basis points per independently funded month.

| Signal | Identified months | Mean | Median | 95% block interval | Three-signal interval |
|---|---:|---:|---:|---:|---:|
| Reversal | 34/34 | 3.11 | 0.00 | [0.00, 8.78] | [0.00, 11.21] |
| Low volatility | 31/34 | 0.00 | 0.00 | [0.00, 0.00] | [0.00, 0.00] |
| Amihud illiquidity | 32/34 | 5.71 | 0.00 | [0.23, 14.51] | [-0.08, 17.13] |

The Amihud mean is sensitive to a small number of openings. Five identified differences were positive, two were negative, and the other 25 were zero. One month contributed +135.10 bp. The family-adjusted interval includes zero. All identifiable low-volatility pairs produced the same fills; three months remain unresolved.

## Fixed-fill commission check

The order-level fee bridge holds actual fills and positions fixed. Waiving all charges adds cumulative paid commission, sell-side tax and impact to liquid equity with zero interest. A CNY 5 minimum per filled opening order adds only the shortfall between the floor and its proportional commission. Rejected orders pay zero. Negative implied cash identifies a ticket set that requires resizing if the minimum is imposed in a self-financing portfolio. The fee bridge can also take a continuous ledger returned by the same harness.

## Reproduction

Run the tests with the project dependencies and generated fixtures.

```sh
python -m pytest -q tests/test_counterfactual_public.py
```

With the privately acquired panel, regenerate the research tables in another directory.

```sh
python -m counterfactual.development --panel data/execution_panel.parquet --output /tmp/paired-months
```

The data reader restricts inputs to calendar years 2010–2012 before constructing origins, labels or costs. The three scores and the monthly decision schedule are shared with the original development research. No public price download is required to inspect the [monthly output](results/development_months.csv), [summary](results/development_summary.csv) or [unsigned all-A-share protocol](FREEZE_DRAFT.md).
