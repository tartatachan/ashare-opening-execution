"""Development-only matched-horizon RankIC. Both opens must fall in 2010–2012."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

if __package__:
    from .monthly_decisions import build_decisions
else:
    from monthly_decisions import build_decisions

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ("reversal", "low_vol", "amihud")


def monthly_rows(db):
    build_decisions(db)
    # Use the exchange calendar even when a name lacks a quote at one of the endpoints.
    return db.sql("""
        WITH sessions AS (
            SELECT date, lead(date) OVER (ORDER BY date) AS next_open,
                   row_number() OVER (PARTITION BY year(date), month(date) ORDER BY date) AS dom
            FROM (SELECT DISTINCT date FROM p WHERE date BETWEEN DATE '2010-01-01' AND DATE '2012-12-31')
        ), periods AS (
            SELECT date, next_open AS entry_date, lead(next_open) OVER (ORDER BY date) AS exit_date
            FROM sessions WHERE dom=1
        )
        SELECT f.date, m.entry_date, m.exit_date, f.code, f.reversal, f.low_vol, f.amihud,
               CASE WHEN a.is_suspended=false AND b.is_suspended=false
                         AND a.price_segment=f.price_segment AND b.price_segment=f.price_segment
                         AND a.open>0 AND b.open>0 AND a.open_adj_factor>0 AND b.open_adj_factor>0
                    THEN (b.open*b.open_adj_factor)/(a.open*a.open_adj_factor)-1 END AS label,
               CASE WHEN a.is_suspended=false AND a.bound_status='known'
                         AND a.is_open_limit_up IS NOT NULL AND a.is_open_limit_down IS NOT NULL
                    THEN NOT (a.is_open_limit_up OR a.is_open_limit_down) END AS pass_entry
        FROM decisions f JOIN periods m USING (date)
        LEFT JOIN p a ON a.code=f.code AND a.date=m.entry_date
        LEFT JOIN p b ON b.code=f.code AND b.date=m.exit_date
        WHERE m.exit_date IS NOT NULL ORDER BY f.date, f.code
    """).df()


def describe(rows):
    detail = []
    for date, group in rows.groupby("date", sort=True):
        labeled = group.loc[group.label.notna()]
        eligible = labeled.loc[labeled.pass_entry.eq(True)]
        row = dict(
            decision=date,
            entry=group.entry_date.iloc[0],
            exit=group.exit_date.iloc[0],
            origin_names=len(group),
            labeled_names=len(labeled),
            pass_names=len(eligible),
            blocked_labeled=int(labeled.pass_entry.eq(False).sum()),
            unknown_entry_labeled=int(labeled.pass_entry.isna().sum()),
        )
        for scope, subset in [("labeled", labeled), ("pass", eligible)]:
            ranks = subset[[*SIGNALS, "label"]].rank(method="average")
            for signal in SIGNALS:
                row[f"{signal}_{scope}"] = (
                    ranks[signal].corr(ranks.label) if len(subset) >= 30 else np.nan
                )
        detail.append(row)
    if not detail:
        raise ValueError("No complete development holding periods")
    return pd.DataFrame(detail)


def summarize(detail):
    rows = []
    for signal in SIGNALS:
        pair = detail[[f"{signal}_labeled", f"{signal}_pass"]].dropna().to_numpy()
        n = len(pair)
        if n < 3:
            raise ValueError("Too few comparable months")
        # Same contiguous calendar-month draws for both series; gaps cannot be silently bridged.
        dates = pd.PeriodIndex(
            detail.loc[
                detail[f"{signal}_labeled"].notna() & detail[f"{signal}_pass"].notna(),
                "decision",
            ],
            freq="M",
        )
        if not (np.diff(dates.asi8) == 1).all():
            raise ValueError("Non-contiguous monthly RankIC sample")
        rng = np.random.default_rng(20261210)
        block = 3
        starts = rng.integers(0, n, size=(10000, (n + block - 1) // block, 1))
        draws = ((starts + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
        for scope, values in [
            ("labeled", pair[:, 0]),
            ("pass", pair[:, 1]),
            ("pass_minus_labeled", pair[:, 1] - pair[:, 0]),
        ]:
            means = values[draws].mean(axis=1)
            low, high = np.quantile(means, [0.025, 0.975])
            family_low, family_high = np.quantile(
                means, [0.025 / len(SIGNALS), 1 - 0.025 / len(SIGNALS)]
            )
            rows.append(
                dict(
                    signal=signal,
                    sample=scope,
                    periods=n,
                    mean_rankic=values.mean(),
                    lo95=low,
                    hi95=high,
                    three_signal_lo=family_low,
                    three_signal_hi=family_high,
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", type=Path, default=ROOT / "data/execution_panel.parquet"
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("monthly_results")
    )
    args = parser.parse_args()
    with duckdb.connect() as db:
        db.execute("SET threads=1")
        db.read_parquet(str(args.panel)).filter(
            "date BETWEEN DATE '2010-01-01' AND DATE '2012-12-31'"
        ).create_view("p")
        detail = describe(monthly_rows(db))
    result = summarize(detail)
    args.output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(args.output / "months.csv", index=False, float_format="%.10g")
    result.to_csv(args.output / "metrics.csv", index=False, float_format="%.10g")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
