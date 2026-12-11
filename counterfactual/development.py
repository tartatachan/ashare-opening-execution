"""2010–2012 monthly opening counterfactuals; only aggregate outputs are written."""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .paired import paired_open
from signal_development.monthly_decisions import build_decisions

ROOT = Path(__file__).resolve().parents[1]
SIGNALS = ("reversal", "low_vol", "amihud")


def top_decile(group, signal):
    scores = group[signal]
    seats = max(1, len(group) // 10)
    cut = scores.nlargest(seats).iloc[-1]
    ties = scores.eq(cut)
    above = scores.gt(cut)
    weight = (above.astype(float) + ties * ((seats - above.sum()) / ties.sum())) / seats
    return group.loc[weight.gt(0), ["date", "code"]].assign(weight=weight[weight.gt(0)])


def monthly_interval(origins, differences):
    """Circular-block interval of the paired mean conditional on mark identification."""
    months = pd.PeriodIndex(origins, freq="M")
    values = np.asarray(differences, dtype=float)
    n = len(values)
    if len(months) != n or n < 3 or not (np.diff(months.asi8) == 1).all():
        raise ValueError("need one row per consecutive origin month")
    if np.isinf(values).any():
        raise ValueError("nonfinite paired difference")
    rng = np.random.default_rng(20261210)
    starts = rng.integers(0, n, size=(10000, (n + 2) // 3, 1))
    sampled = values[((starts + np.arange(3)) % n).reshape(len(starts), -1)[:, :n]]
    counts = np.isfinite(sampled).sum(axis=1)
    means = np.nansum(sampled[counts > 0], axis=1) / counts[counts > 0]
    probs = [0.025, 0.975, 0.025 / len(SIGNALS), 1 - 0.025 / len(SIGNALS)]
    lo, hi, adj_lo, adj_hi = np.quantile(means, probs) if len(means) else (np.nan,) * 4
    return dict(
        lo95_bp=10000 * lo,
        hi95_bp=10000 * hi,
        three_signal_lo_bp=10000 * adj_lo,
        three_signal_hi_bp=10000 * adj_hi,
        resamples_with_no_pair=int((counts == 0).sum()),
    )


def run(path, output):
    with duckdb.connect() as db:
        # This relation scopes every downstream query, including calendar and feature history.
        db.read_parquet(str(path)).filter(
            "date BETWEEN DATE '2010-01-01' AND DATE '2012-12-31'"
        ).create_view("p")
        build_decisions(db)
        features = db.sql("SELECT * FROM decisions ORDER BY date, code").df()
        market = (
            db.sql("""SELECT date,code,open,close,open_adj_factor,adj_close,amount,
                                 is_suspended,is_open_limit_up,is_open_limit_down,price_segment
                            FROM p ORDER BY date,code""")
            .df()
            .set_index("date", drop=False)
        )
    sessions = pd.DatetimeIndex(market.index.unique())
    first = sessions.to_series().groupby(sessions.to_period("M")).first()
    records = []
    for origin, group in features.groupby("date", sort=True):
        next_month = origin.to_period("M") + 1
        if next_month not in first.index:
            continue
        next_origin = first.loc[next_month]
        j = sessions.get_loc(next_origin) + 1
        if j >= len(sessions):
            continue
        exit_date = sessions[j]
        entry = sessions[sessions.get_loc(origin) + 1]
        warmup = sessions[max(0, sessions.get_loc(origin) - 20)]
        quotes = market.loc[warmup:exit_date].reset_index(drop=True)
        for signal in SIGNALS:
            weights = top_decile(group, signal)
            try:
                row = paired_open(quotes, weights, sessions, exit_date)
            except ValueError as err:
                # One leg cannot be marked on intervening dates; keep the period in the denominator.
                if not str(err).startswith(
                    (
                        "missing held security",
                        "missing close mark",
                        "missing prior mark",
                    )
                ):
                    raise
                row = dict(
                    origin=origin,
                    entry=entry,
                    exit=exit_date,
                    orders=len(weights),
                    status="unresolved_intermediate_mark",
                )
            else:
                if pd.isna(row["relaxed_minus_strict"]):
                    row["status"] = "unresolved_exit_mark"
                elif pd.isna(row["strict_return"]) or pd.isna(row["relaxed_return"]):
                    row["status"] = "paired_difference_only"
                else:
                    row["status"] = "priced"
            records.append(dict(signal=signal, **row))
    detail = pd.DataFrame(records)
    if detail.empty:
        raise ValueError("no complete calendar periods in the development interval")
    summary = []
    for signal, group in detail.groupby("signal", sort=False):
        priced = group[group.status.eq("priced")]
        paired = group[group.relaxed_minus_strict.notna()]
        fee_observed = group[group.strict_floor_extra_yuan.notna()]
        interval = monthly_interval(group.origin, group.relaxed_minus_strict)
        summary.append(
            dict(
                signal=signal,
                months=len(group),
                priced_both_levels=len(priced),
                identified_differences=len(paired),
                unresolved_differences=len(group) - len(paired),
                identified_months_with_limit=int(paired.known_limit_blocks.gt(0).sum()),
                mean_strict_return=priced.strict_return.mean(),
                mean_relaxed_return=priced.relaxed_return.mean(),
                mean_identified_relaxed_minus_strict_bp=10000
                * paired.relaxed_minus_strict.mean(),
                median_identified_bp=10000 * paired.relaxed_minus_strict.median(),
                min_identified_bp=10000 * paired.relaxed_minus_strict.min(),
                max_identified_bp=10000 * paired.relaxed_minus_strict.max(),
                positive_identified=int(paired.relaxed_minus_strict.gt(0).sum()),
                negative_identified=int(paired.relaxed_minus_strict.lt(0).sum()),
                fee_observed_months=len(fee_observed),
                mean_floor_extra_yuan=fee_observed.strict_floor_extra_yuan.mean(),
                floor_unfunded_months=int(fee_observed.strict_floor_unfunded.sum()),
                **interval,
            )
        )
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / "development_months.csv", index=False, float_format="%.10g")
    results = pd.DataFrame(summary)
    results.to_csv(
        output / "development_summary.csv", index=False, float_format="%.10g"
    )
    print(results.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--panel", type=Path, default=ROOT / "data/execution_panel.parquet"
    )
    cli.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = cli.parse_args()
    run(args.panel, args.output)
