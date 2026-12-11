"""Replay the bundled synthetic quotes through the research ledger."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from harness import CostModel, backtest
from public_demo.sample import MANIFEST, SAMPLE


def load_fixture():
    raw = gzip.decompress(SAMPLE.read_bytes())
    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if hashlib.sha256(raw).hexdigest() != meta["sha256_uncompressed"]:
        raise ValueError("synthetic sample digest differs from its manifest")
    return pd.read_csv(io.BytesIO(raw), parse_dates=["date"])


def reversal_targets(panel):
    """Equal-weight the ten largest 20-session declines at each eligible month end."""
    closes = panel.pivot(index="date", columns="code", values="adj_close").sort_index()
    declines = 1 - closes / closes.shift(20)
    dates = closes.index.to_series()
    month_ends = dates.groupby(dates.dt.to_period("M")).last()
    selections = []
    for stamp in month_ends[month_ends < dates.iloc[-1]]:
        ranked = (
            declines.loc[stamp].dropna().sort_values(ascending=False, kind="stable")
        )
        if len(ranked) >= 10:
            # Pivot columns are sorted by code, the deterministic tie break for this demo.
            selections.extend((stamp, code, 0.1) for code in ranked.index[:10])
    return pd.DataFrame(selections, columns=["date", "code", "weight"])


def run(output):
    panel = load_fixture()
    weights = reversal_targets(panel)
    calendar = panel.date.drop_duplicates().sort_values()
    ledger = backtest(
        panel,
        weights=weights,
        cost_model=CostModel(),
        initial_cash=1_000_000,
        trading_calendar=calendar,
        book_mode="long_only",
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [
        ("targets", weights),
        ("daily", ledger.daily),
        ("orders", ledger.orders),
        ("positions", ledger.positions),
    ]:
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.12g")
    summary = {
        "dataset": "synthetic_50x252",
        "synthetic": True,
        "securities": panel.code.nunique(),
        "sessions": len(calendar),
        "panel_rows": len(panel),
        "rebalances": weights.date.nunique(),
        "orders": len(ledger.orders),
        "status_counts": {
            k: int(v)
            for k, v in ledger.orders.status.value_counts().sort_index().items()
        },
        "synthetic_end_nav": round(ledger.daily.nav.iloc[-1], 8),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/public-demo"))
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))


if __name__ == "__main__":
    main()
