"""Synthetic ledger workload for profiling. This never reads or emits financial returns."""

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .ledger import backtest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--names", type=int, default=1000)
    parser.add_argument("--sessions", type=int, default=500)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.names < 10 or args.sessions <= 21:
        parser.error("provide at least ten assets and twenty-two sessions")
    seed = 20261209
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=args.sessions)
    codes = np.array([f"S{i:05d}" for i in range(args.names)])
    returns = rng.normal(0.0, 0.005, (args.sessions, args.names))
    closes = 10 * np.exp(np.cumsum(returns, axis=0))
    opens = np.vstack([closes[:1], closes[:-1]])
    market = pd.DataFrame(
        {
            "code": np.tile(codes, args.sessions),
            "date": np.repeat(dates, args.names),
            "open": opens.ravel(),
            "close": closes.ravel(),
            "adj_close": closes.ravel(),
            "open_adj_factor": 1.0,
            "amount": 5e6,
            "is_suspended": False,
            "is_open_limit_up": False,
            "is_open_limit_down": False,
        }
    )
    rebalances = dates[20:-1:5]
    score = pd.DataFrame(
        {
            "code": np.tile(codes, len(rebalances)),
            "date": np.repeat(rebalances, args.names),
            "score": rng.standard_normal(len(rebalances) * args.names),
        }
    )
    start = time.perf_counter()
    ledger = backtest(market, signal=score, trading_calendar=dates)
    elapsed = time.perf_counter() - start
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "workload": "synthetic_only",
        "seed": seed,
        "names": args.names,
        "sessions": args.sessions,
        "rebalance_every": 5,
        "input_rows": len(market),
        "order_rows": len(ledger.orders),
        "position_rows": len(ledger.positions),
        "ledger_seconds": elapsed,
        "process_high_water_rss_mib": ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
