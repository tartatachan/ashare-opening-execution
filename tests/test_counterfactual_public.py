"""Hand-calculated opening orders; fixtures contain no exchange data."""

import numpy as np
import pandas as pd
import pytest

from counterfactual.paired import fee_bridge, paired_open
from harness import CostModel, backtest


def tape():
    dates = pd.date_range("2001-01-02", periods=4, freq="B")
    rows = []
    for date in dates:
        for code in "ABCD":
            price = 12.0 if date == dates[-1] and code == "A" else 10.0
            rows.append(
                dict(
                    date=date,
                    code=code,
                    open=price,
                    close=10.0,
                    open_adj_factor=1.0,
                    adj_close=10.0,
                    amount=10000.0,
                    is_suspended=False,
                    is_open_limit_up=False,
                    is_open_limit_down=False,
                    price_segment=1,
                )
            )
    panel = pd.DataFrame(rows)
    at_entry = panel.date.eq(dates[1])
    panel.loc[at_entry & panel.code.eq("A"), "is_open_limit_up"] = True
    panel.loc[at_entry & panel.code.eq("B"), "is_suspended"] = True
    panel["is_open_limit_down"] = panel.is_open_limit_down.astype("boolean")
    panel.loc[at_entry & panel.code.eq("C"), "is_open_limit_down"] = pd.NA
    targets = pd.DataFrame({"date": dates[0], "code": list("ABCD"), "weight": 0.25})
    return dates, panel, targets


FREE = CostModel(0, 0, 0)


def test_same_instructions_and_conditional_limit_contribution():
    dates, panel, targets = tape()
    result = paired_open(panel, targets, dates, dates[-1], initial_cash=100, costs=FREE)
    assert result["strict_fills"] == 1 and result["relaxed_fills"] == 2
    assert (
        result["known_limit_blocks"]
        == result["unknown_limit_blocks"]
        == result["suspensions"]
        == 1
    )
    assert result["strict_return"] == 0.0
    assert result["relaxed_minus_strict"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "problem", ["suspended", "missing_open", "changed_segment", "missing_row"]
)
def test_censor_exit_without_manufacturing_a_sale(problem):
    dates, panel, targets = tape()
    mask = panel.date.eq(dates[-1]) & panel.code.eq("A")
    if problem == "missing_row":
        panel = panel.loc[~mask]
    else:
        field, value = {
            "suspended": ("is_suspended", True),
            "missing_open": ("open", np.nan),
            "changed_segment": ("price_segment", 2),
        }[problem]
        panel.loc[mask, field] = value
    result = paired_open(panel, targets, dates, dates[-1], initial_cash=100, costs=FREE)
    assert result["strict_unmarked"] == 0 and result["relaxed_unmarked"] == 1
    assert np.isnan(result["relaxed_minus_strict"])


def test_ledger_cost_bridge_and_per_order_floor_cash_check():
    dates, panel, _ = tape()
    panel = panel.loc[panel.code.eq("D")]
    weights = pd.DataFrame({"date": dates[:2], "code": "D", "weight": [1.0, 0.0]})
    book = backtest(
        panel,
        weights=weights,
        initial_cash=100.0,
        trading_calendar=dates,
        book_mode="long_only",
        cost_model=CostModel(0.01, 0.02, 0.0),
    )
    daily = fee_bridge(book)
    assert daily.zero_fee_equity.iloc[-1] == pytest.approx(100.0)
    assert daily.floor_cash.min() < 0  # Exact fills would require extra initial cash.
    notional = 100.0 / 1.01
    assert daily.floor_equity.iloc[-1] == pytest.approx(100.0 - 10.0 - 0.02 * notional)
    book.orders.loc[0, "commission"] += 0.1
    with pytest.raises(ValueError, match="charges disagree"):
        fee_bridge(book)


def test_unknown_boundary_is_preserved_even_with_known_opposite_side():
    dates, panel, targets = tape()
    panel.loc[panel.date.eq(dates[1]) & panel.code.eq("C"), "is_open_limit_up"] = True
    result = paired_open(panel, targets, dates, dates[-1], initial_cash=100, costs=FREE)
    assert result["unknown_limit_blocks"] == 1 and result["relaxed_fills"] == 2


def test_missing_calendar_prints_on_entry_leave_whole_basket_unfilled():
    dates, panel, targets = tape()
    panel = panel.loc[~panel.date.eq(dates[1])]
    result = paired_open(
        panel, targets, dates, dates[-1], initial_cash=100.0, costs=FREE
    )
    assert result["strict_fills"] == result["relaxed_fills"] == 0
    assert result["relaxed_minus_strict"] == 0


def test_blocked_order_is_uncharged_under_minimum():
    dates, panel, targets = tape()
    result = paired_open(
        panel, targets, dates, dates[-1], initial_cash=100.0, costs=FREE
    )
    assert result["orders"] == 4
    assert result["strict_floor_extra_yuan"] == 5.0


def test_shared_missing_exit_mark_cancels_with_identical_quantities():
    dates, panel, targets = tape()
    panel.loc[panel.date.eq(dates[-1]) & panel.code.eq("D"), "is_suspended"] = True
    result = paired_open(
        panel, targets, dates, dates[-1], initial_cash=100.0, costs=FREE
    )
    assert np.isnan(result["strict_return"]) and np.isnan(result["relaxed_return"])
    assert result["strict_unmarked"] == result["relaxed_unmarked"] == 1
    assert result["different_unmarked"] == 0
    assert result["relaxed_minus_strict"] == pytest.approx(0.05)


def test_shared_name_with_unequal_cash_scaled_units_needs_exit_mark():
    dates, panel, targets = tape()
    targets = targets[targets.code.isin(["A", "D"])].assign(weight=0.5)
    # The relaxed book cannot buy the full basket after an opening gap in A.
    panel.loc[panel.date.eq(dates[1]) & panel.code.eq("A"), "open"] = 15.0
    panel.loc[panel.date.eq(dates[-1]) & panel.code.eq("D"), "is_suspended"] = True
    result = paired_open(
        panel, targets, dates, dates[-1], initial_cash=100.0, costs=FREE
    )
    assert result["different_unmarked"] == 1
    assert np.isnan(result["relaxed_minus_strict"])


def test_month_block_resampling_preserves_unidentified_months():
    from counterfactual.development import monthly_interval

    months = pd.date_range("2010-01-01", periods=12, freq="MS")
    differences = [np.nan] * 12
    differences[4] = 0.001
    result = monthly_interval(months, differences)
    assert result["lo95_bp"] == pytest.approx(10.0)
    assert result["hi95_bp"] == pytest.approx(10.0)
    assert 0 < result["resamples_with_no_pair"] < 10000
    with pytest.raises(ValueError, match="consecutive"):
        monthly_interval(months.delete(2), differences[1:])
