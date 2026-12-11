# Reproducing the execution study

## Run the ledger and check the published tables

From the repository root, use Python 3.11. The checks and demo run offline once the dependencies are installed.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make delivery-check PYTHON=.venv/bin/python
make demo PYTHON=.venv/bin/python
```

The demo writes instructions, orders, positions, daily cash balances and a summary under `build/demo/`. Its 50 fictional stocks produce 186 attempted orders over 11 rebalances. Inspect the 2 suspension rejections, 1 opening-limit rejection and 50 cash-limited fills in `orders.csv`, then reconcile the filled amounts against the cash account. [Demo rules and generator](public_demo/README.md)

The historical tables contain aggregate observations computed on separate Shanghai/Shenzhen market data. The offline checks use the released monthly rows to recompute the means and paired intervals. Each of 10,000 resamples draws three-month circular blocks using seed 20261210. The two accounts always use the same dates. [Paired baskets](counterfactual/README.md) · [Rank calculations](signal_development/MONTHLY.md)

To regenerate the README figure, install the optional plotting dependency and run:

```sh
.venv/bin/python -m pip install matplotlib==3.10.9
.venv/bin/python reports/plot_monthly.py
```

## Refit with the historical inputs

The study used two versioned panels derived from third-party market data. If you have access to the same panels, set `STUDY_INPUTS` to the directory containing their `data/` subdirectory. Verify their fingerprints before refitting. [Acquisition notes and license terms](DATA_LICENSE.md) · [Input manifest](provenance/assets.json)

```sh
.venv/bin/python provenance/assets.py verify derived-sh_sz_audit_panel derived-execution --root "$STUDY_INPUTS"
.venv/bin/python -m signal_development.monthly_alignment --panel "$STUDY_INPUTS/data/execution_panel.parquet" --output build/ranks
.venv/bin/python -m counterfactual.development --panel "$STUDY_INPUTS/data/execution_panel.parquet" --output build/baskets
.venv/bin/python -m execution_ml.run --panel "$STUDY_INPUTS/data/sh_sz_audit_panel.parquet" --output build/ml
.venv/bin/python -m execution_ml.transfer --original-panel "$STUDY_INPUTS/data/sh_sz_audit_panel.parquet" --expanded-panel "$STUDY_INPUTS/data/execution_panel.parquet" --model build/ml/model.json --output build/ml
```

Compare the output directories with `signal_development/monthly_results/`, `counterfactual/results/` and `execution_ml/results/`, respectively. For this edition, the ten result files reproduced exactly on the two pinned panels. The transfer test scores additional coverage in the same calendar year with frozen coefficients. The all-A-share strategy holdout was outside these runs.
