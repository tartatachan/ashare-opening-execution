import pandas as pd
import pytest

from harness import CostModel, backtest


def fixture(weight=0.5):
    dates = pd.date_range("2022-02-07", periods=5)
    rows = []
    for d in dates:
        rows.append((d, "B", 10.0, 10.0, 1.0, 10.0, 80000.0, False, False, False))
    for i, d in enumerate(dates[:3]):
        # Last available positive close was 22, then confirmed suspension.
        rows.append(
            (
                d,
                "A",
                20.0,
                22.0,
                1.0,
                22.0 if i else 20.0,
                80000.0,
                i == 2,
                False,
                False,
            )
        )
    cols = [
        "date",
        "code",
        "open",
        "close",
        "open_adj_factor",
        "adj_close",
        "amount",
        "is_suspended",
        "is_open_limit_up",
        "is_open_limit_down",
    ]
    targets = pd.DataFrame(
        [(dates[0], "A", weight), (dates[2], "A", 0.0)],
        columns=["date", "code", "weight"],
    )
    return dates, pd.DataFrame(rows, columns=cols), targets


def run(q, t, **kwargs):
    return backtest(
        q,
        weights=t,
        book_mode="long_only",
        initial_cash=100,
        cost_model=CostModel(0, 0, 0),
        **kwargs,
    )


def test_claim_transfer_is_not_sale_or_deemed_recovery():
    dates, q, t = fixture()
    result = run(q, t, exit_policy="pending_claims", verified_exits={"A": dates[3]})
    r = result.claims.iloc[0]
    assert (r.transfer_date, r.code, r.verified_exit_date, r.last_mark_date) == (
        dates[3],
        "A",
        dates[3],
        dates[1],
    )
    assert (
        r.adjusted_units,
        r.last_adjusted_mark,
        r.reference_amount,
        r.cash_credited,
    ) == (2.5, 22.0, 55.0, 0.0)
    assert list(result.daily.cash) == [100.0, 50.0, 50.0, 50.0, 50.0]
    assert list(result.daily.equity) == [100.0, 105.0, 105.0, 50.0, 50.0]
    assert list(result.daily.claims_transferred_reference) == [0.0, 0.0, 0.0, 55.0, 0.0]
    assert list(result.daily.pending_reference_amount) == [0.0, 0.0, 0.0, 55.0, 55.0]
    assert list(result.daily.sell_amount) == [0.0] * 5
    assert list(result.orders.status) == ["filled", "verified_venue_exit"]
    assert result.orders.iloc[-1].filled_units == 0


@pytest.mark.parametrize("exits", [{}, {"A": "2022-03-01"}, {"Z": "2022-02-07"}])
def test_unverified_missing_security_still_fails(exits):
    _, q, t = fixture()
    with pytest.raises(ValueError, match="missing held security"):
        run(q, t, exit_policy="pending_claims", verified_exits=exits)


def test_default_strict_missing_asset_fails():
    _, q, t = fixture()
    with pytest.raises(ValueError, match="missing held security"):
        run(q, t)


def test_present_unusable_quote_still_fails():
    dates, q, t = fixture()
    extra = q[q.code == "A"].tail(1).copy()
    extra["date"] = dates[3]
    extra["is_suspended"] = pd.NA
    with pytest.raises(ValueError, match="missing held security"):
        run(
            pd.concat([q, extra]),
            t,
            exit_policy="pending_claims",
            verified_exits={"A": dates[3]},
        )


def test_allow_zero_liquid_nav_without_cash_recovery():
    dates, q, t = fixture(weight=1)
    result = run(q, t, exit_policy="pending_claims", verified_exits={"A": dates[3]})
    assert result.daily.iloc[-1].nav == 0
    assert pd.isna(result.daily.iloc[-1].net_return)
    assert result.daily.iloc[-1].pending_reference_amount == 110


def test_pending_not_available_for_short_books():
    dates, q, t = fixture()
    with pytest.raises(ValueError, match="long_only"):
        backtest(
            q, weights=t, exit_policy="pending_claims", verified_exits={"A": dates[3]}
        )
