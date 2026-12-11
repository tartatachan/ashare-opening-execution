import duckdb
import numpy as np
import pandas as pd
import pytest

from signal_development.monthly_alignment import monthly_rows, describe, summarize


def test_holding_periods_use_next_scheduled_opens_and_same_segment():
    dates = pd.bdate_range("2011-12-01", "2012-04-05")
    rows = []
    for code in ("A", "B"):
        for i, date in enumerate(dates):
            # Remove an endpoint for B. The next available quote must never replace it.
            if code == "B" and date == pd.Timestamp("2012-03-02"):
                continue
            price = 10 + i / 10
            rows.append(
                dict(
                    date=date,
                    code=code,
                    open=price,
                    close=price,
                    preclose=price,
                    amount=1000,
                    vendor_day_return=0.01,
                    is_suspended=False,
                    price_segment=int(
                        code == "A" and date >= pd.Timestamp("2012-04-02")
                    ),
                    bound_status="known",
                    is_open_limit_up=date == pd.Timestamp("2012-02-02"),
                    is_open_limit_down=False,
                    open_adj_factor=1.0,
                )
            )
    data = pd.DataFrame(rows)
    with duckdb.connect() as db:
        db.register("p", data)
        table = monthly_rows(db)
    a = table[table.code == "A"].set_index("date")
    feb = a.loc["2012-02-01"]
    assert (feb.entry_date, feb.exit_date) == (
        pd.Timestamp("2012-02-02"),
        pd.Timestamp("2012-03-02"),
    )
    prices = data[data.code == "A"].set_index("date").open
    assert feb.label == pytest.approx(
        prices.loc[feb.exit_date] / prices.loc[feb.entry_date] - 1
    )
    assert not feb.pass_entry
    assert np.isnan(a.loc["2012-03-01"].label)
    assert np.isnan(
        table[(table.code == "B") & (table.date == "2012-02-01")].iloc[0].label
    )
    assert pd.Timestamp("2012-04-02") not in table.date.values


def test_monthly_average_ranks_include_ties_and_blocked_names():
    x = np.arange(36) // 2
    labels = np.arange(36, dtype=float)
    labels[-1] = np.nan
    samples = []
    for t in pd.date_range("2011-01-01", periods=4, freq="MS"):
        samples.append(
            pd.DataFrame(
                dict(
                    date=t,
                    entry_date=t,
                    exit_date=t + pd.offsets.MonthBegin(),
                    code=range(36),
                    reversal=x,
                    amihud=x,
                    low_vol=-x,
                    label=labels,
                    pass_entry=[True] * 33 + [False, None, True],
                )
            )
        )
    periods = describe(pd.concat(samples))
    assert periods.iloc[0][
        [
            "origin_names",
            "labeled_names",
            "pass_names",
            "blocked_labeled",
            "unknown_entry_labeled",
        ]
    ].tolist() == [36, 35, 33, 1, 1]
    assert 0.99 < periods.iloc[0].reversal_pass < 1
    assert periods.iloc[0].low_vol_pass == -periods.iloc[0].reversal_pass
    report = summarize(periods)
    assert (report.periods == 4).all()
    assert (report.lo95 == report.hi95).all()
