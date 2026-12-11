# Next-open execution ledger

Run from the project root. The tests contain hand-computed values for NAV, a perfect decile ranking, two-sided turnover, impact, opening blocks, suspension, resumption and a split.

```sh
python -m pytest -q harness/tests
python -m harness.benchmark --output harness/benchmark_sample.json
```

With only NumPy and pandas installed, the equivalent test command is `python -m unittest discover -s harness/tests -v`. The benchmark generates a synthetic workload. It records process high-water RSS (includes construction of the fixture) and elapsed time inside the ledger. Measurements for the real all-share panel require the verified panel and an exchange session calendar.

## Data contract

Call `from harness import CostModel, backtest, rank_ic`. All input tables use one row per date and security. Supply the complete exchange calendar to detect dates absent for every security. Use a market observation panel that retains suspended holdings even when ineligible for selection. Apply point-in-time universe membership in the signal builder.

| Column | Available by | Definition |
| --- | --- | --- |
| date, code | Session start | Exchange session date and stable security identifier |
| open | Execution at open | Actual unadjusted auction price, local currency |
| close, adj_close | Close | Exchange closing quote and a causal total-return closing mark on a consistent adjusted-unit basis |
| open_adj_factor | Opening auction | Conversion from current raw price to the same units as the closing marks. The data adapter must establish when this conversion was available. On ordinary dates it can carry a previously known factor. A corporate-action date requires the action/reference price effective at the open. |
| amount | Close | Daily traded amount in the same currency as `initial_cash`. Zero volume on a confirmed suspension is allowed. |
| is_suspended | Open | True for confirmed suspension, null for unknown |
| is_open_limit_up, is_open_limit_down | Open | Whether the opening auction price equals an applicable price limit. The strict symmetric order-block rule uses both indicators on buys and sells. A closing limit or intraday touch does not establish the opening status. |

Use `backtest(panel, weights=weights, cost_model=CostModel(), initial_cash=..., trading_calendar=...)` with close-stamped `date/code/weight`. Each represented date supplies the complete target. An omitted position receives target zero on such dates. Dates without targets hold existing positions. To liquidate a book, supply an explicit zero target on the decision date. The final session marks the book and does not implicitly liquidate it. An alternative `backtest(panel, signal=scores, ...)` accepts close-stamped `date/code/score`, holds half the target gross exposure in each of the highest and lowest deciles, and shares remaining tail seats equally among all securities tied at each selection boundary. Overlapping tied tails cancel on the same security. Realized gross may then be below one. Require at least ten valid scores and nonconstant ranks.

## Event and cost conventions

1. After close on day `t`, use end-of-day equity, target weights, current adjusted marks and units already held to size signed orders. Orders go to the following session only.
2. At its opening auction, fill those units at `open × open_adj_factor` or record the rejection. Gaps can move realized weights away from their targets. Blocked orders expire. First book eligible sales net of their costs. If cash, including these proceeds, cannot fund all eligible buys and their fees, apply one common fill fraction across those buys (including buy-to-cover). The cash constraint uses linear commission and impact proportional to filled value to the power 1.5. The order log records requested units, filled units and cash-limited status. This assumes simultaneous fractional auction fills and access to proceeds from the same auction.
3. Commission applies on absolute traded amount at the fixed rate 0.00025. Sales, including opening shorts, incur the fixed research scenario tax 0.0005. Impact in currency units equals `abs(Q) × 0.1 × sigma20 × sqrt(abs(Q)/ADV20)`, where `Q` is signed fill value. Both inputs use twenty exchange sessions through the signal close. Sigma uses adjusted close-to-close returns and a sample standard deviation. Missing history rejects an order under the positive-impact specification.
4. After the close, mark signed positions in the same adjusted units. Confirmed suspensions carry the last valid mark. A missing or unresolved held-security row fails the run. A verified delisting settlement must be represented by a separately justified terminal cash-flow policy before using a full-history portfolio that crosses such an event.
5. The daily book reports currency cash, equity, NAV relative to starting equity, gross and net return, both traded legs and fees. Gross return adds today's costs back to the realized net book before dividing by previous close equity. A fully independent frictionless path requires a second run with all costs set to zero. One-way turnover is half the sum of buy and sell values divided by previous close equity. A first fully invested purchase therefore counts as 50%. Orders contain both signal date and execution date. The positions table reports end-of-day signed adjusted units and their value.

## Interpretation

Set `book_mode="long_only"` to reject all negative targets. The default `research_spread` mode is recorded in the returned ledger and allows synthetic short positions. The signed book measures the return spread under stated execution and cost assumptions. Historical borrow inventory and fees, board-lot rounding, auction queue priority, short-sale margin and venue-specific clearing rules require additional information. Tax rates here are a constant scenario over the sample. Positions are denominated in total-return units. A full cash-dividend or rights ledger needs point-in-time corporate-action records. A paper long–short spread and a financeable, legally shortable portfolio support different claims.

To measure the specified ten-year cross-sectional workload on synthetic inputs, run `python -m harness.benchmark --names 5000 --sessions 2500 --output harness/benchmark_scale.json`. The real exchange calendar, market coverage and liquidity constraints require a separate true-panel assessment.
