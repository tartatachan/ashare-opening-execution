# An offline walk through the execution ledger

The fixture contains 50 invented securities and 252 hypothetical sessions distributed across calendar year 2000. Every row, identifier and session comes from the generator. The dates form a demonstration clock, and all currency amounts are in arbitrary units. This sample exercises the book under reproducible conditions. Empirical signal and execution results are reported separately in the research tables.

From the repository root, after installing the pinned Python dependencies:

```sh
python -m public_demo --output build/public-demo
python -m pytest -q tests/test_public_demo.py
```

Start with `build/public-demo/orders.csv`. Compare an order's `signal_date` to its execution `date`, then compare `requested_units` to `filled_units`. This sample has 11 rebalances and 186 attempted orders. Two are rejected for suspension and one at an opening limit. The available cash covers part of the requested units on 50 orders. Follow the fills into `positions.csv` and `daily.csv` to reconcile holdings, costs and cash. `targets.csv` records the instructions issued at each signal close and `summary.json` gives the counts.

## What goes through the engine

At each eligible month-end close, rank stocks by the decline in adjusted close over 20 sessions and assign 10% to each of the ten largest declines. The engine sizes orders at that close and attempts them once at the next open. The cash account starts at 1,000,000. The ledger's shared cost model applies 2.5 basis points commission, 5 basis points sell tax and a square-root impact term using trailing 20-session volatility and turnover. Limits, suspensions and cash constraints go through the same checks used by the research code. These coefficients are example scenario parameters.

## Sample provenance

`sample.py` uses integer-cent draws, a fixed seed of 17031, simulated daily market and security shocks, and independent simulated opening events. An opening limit is ±10% relative to the previous close. Suspended rows carry the previous close and record zero volume. `volume` is shares, `amount` is shares times the midpoint of open and close rounded down to whole currency units, `open_adj_factor` is one and `adj_close` equals the raw close throughout the sample. The fixture does not simulate corporate actions.

```sh
python -m public_demo.sample --output build/regenerated-fixture
```

The SHA-256 in `sample_manifest.json` covers the uncompressed CSV bytes. The test compares regeneration to the shipped fixture byte for byte after decompression.
