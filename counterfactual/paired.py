"""Price the same realized fills and pair one-origin, cash-funded opening baskets."""

import numpy as np
import pandas as pd

from harness import CostModel, backtest


def fee_bridge(book, minimum_commission=5.0):
    """Fixed signed fills and positions, zero interest. Price each fill once."""
    if not np.isfinite(minimum_commission) or minimum_commission < 0:
        raise ValueError("minimum commission must be finite and nonnegative")
    orders = book.orders
    needed = ["signed_amount", "commission", "sell_tax", "impact", "filled_units"]
    if not np.isfinite(orders[needed].to_numpy(dtype=float)).all():
        raise ValueError("nonfinite order quantity, amount or fee")
    if (orders[["commission", "sell_tax", "impact"]] < 0).any().any():
        raise ValueError("negative observed charge")
    if orders.duplicated(["date", "code"]).any():
        raise ValueError(
            "expected at most one opening instruction per security and session"
        )
    filled = orders.filled_units.ne(0)
    if not filled.equals(orders.signed_amount.ne(0)):
        raise ValueError("filled quantity and notional disagree")
    observed = orders[["commission", "sell_tax", "impact"]].sum(axis=1)
    if (observed[~filled] != 0).any():
        raise ValueError("unexpected charge on unfilled order")
    floor_extra = (
        (minimum_commission - orders.commission).clip(lower=0).where(filled, 0.0)
    )
    charges = pd.DataFrame(
        {"paid": observed, "floor_extra": floor_extra, "date": orders.date}
    )
    daily = book.daily.set_index("date")[["cash", "equity", "cost"]].copy()
    if not orders.date.isin(daily.index).all():
        raise ValueError("order outside ledger dates")
    daily = daily.join(charges.groupby("date")[["paid", "floor_extra"]].sum()).fillna(
        {"paid": 0.0, "floor_extra": 0.0}
    )
    if not np.allclose(daily.cost, daily.paid, rtol=1e-10, atol=1e-8):
        raise ValueError("daily and order charges disagree")
    daily["zero_fee_equity"] = daily.equity + daily.paid.cumsum()
    daily["floor_equity"] = daily.equity - daily.floor_extra.cumsum()
    daily["floor_cash"] = daily.cash - daily.floor_extra.cumsum()
    return daily.reset_index()


def _open_value(units, cash, exit_rows, origin_segments):
    """Value nonzero units only. Shared missing marks cancel in a paired difference."""
    units = units[units.ne(0.0)]
    if units.empty:
        return float(cash), 0
    exits = exit_rows.set_index("code").reindex(units.index)
    price = exits.open * exits.open_adj_factor
    valid = (
        exits.is_suspended.eq(False)
        & exits.open.gt(0)
        & exits.open_adj_factor.gt(0)
        & np.isfinite(price)
        & exits.price_segment.eq(origin_segments.reindex(units.index))
    )
    missing = int((~valid.fillna(False)).sum())
    if missing:
        return np.nan, missing
    return float(cash + units.dot(price)), 0


def paired_open(
    panel, weights, sessions, exit_date, initial_cash=1e6, costs=CostModel()
):
    """One monthly cash sleeve; alter only a verified limit block at entry."""
    if weights.empty or weights.date.nunique() != 1 or weights.code.duplicated().any():
        raise ValueError("require one unique origin and at most one target per name")
    if weights.weight.le(0).any():
        raise ValueError("provide the positive long-only targets")
    origin = pd.Timestamp(weights.date.iloc[0])
    sessions = pd.DatetimeIndex(sessions)
    if not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("require a strictly increasing exchange calendar")
    exit_date = pd.Timestamp(exit_date)
    i = sessions.get_loc(origin)
    if i + 1 == len(sessions):
        raise ValueError("no next session for entry")
    entry = sessions[i + 1]
    if exit_date not in sessions or exit_date <= entry:
        raise ValueError("exit must be a later exchange session")
    if panel.duplicated(["date", "code"]).any():
        raise ValueError("duplicate market rows")
    # Up to 20 earlier sessions supply close-only risk and ADV; no new signals afterwards.
    calendar = sessions[max(0, i - 20) : sessions.get_loc(exit_date)]
    source = panel.loc[panel.code.isin(weights.code)]
    quotes = source.loc[source.date.isin(calendar)].copy()
    exits = source.loc[source.date.eq(exit_date)]
    segments = quotes.loc[quotes.date.eq(origin)].set_index("code").price_segment
    # Sparse per-name quote panels must not shorten the exchange calendar. A dummy,
    # never-orderable instrument allows the original ledger to record those sessions.
    missing_days = calendar.difference(quotes.date.unique())
    if len(missing_days):
        sentinel = "__calendar_only__"
        if sentinel in weights.code.values:
            raise ValueError("reserved calendar code in targets")
        placeholders = pd.DataFrame({"date": missing_days, "code": sentinel})
        quotes = pd.concat([quotes, placeholders], ignore_index=True)
    strict = backtest(
        quotes,
        weights=weights,
        cost_model=costs,
        initial_cash=initial_cash,
        trading_calendar=calendar,
        book_mode="long_only",
    )
    relaxed_quotes = quotes.copy()
    flags = ["is_open_limit_up", "is_open_limit_down"]
    can_relax = (
        quotes.date.eq(entry)
        & quotes.is_suspended.eq(False)
        & quotes[flags].notna().all(axis=1)
        & quotes[flags].eq(True).any(axis=1)
    )
    relaxed_quotes.loc[can_relax, flags] = False
    relaxed = backtest(
        relaxed_quotes,
        weights=weights,
        cost_model=costs,
        initial_cash=initial_cash,
        trading_calendar=calendar,
        book_mode="long_only",
    )
    key = ["signal_date", "date", "code"]
    orders = strict.orders.sort_values(key).set_index(key)
    relaxed_orders = relaxed.orders.sort_values(key).set_index(key)
    pd.testing.assert_series_equal(
        orders.requested_units, relaxed_orders.requested_units
    )

    def last_units(book):
        return (
            book.positions.loc[book.positions.date.eq(calendar[-1])]
            .set_index("code")
            .units
        )

    base_units, other_units = last_units(strict), last_units(relaxed)
    base_cash, other_cash = strict.daily.cash.iloc[-1], relaxed.daily.cash.iloc[-1]
    base_nav, base_missing = _open_value(base_units, base_cash, exits, segments)
    relaxed_nav, relaxed_missing = _open_value(other_units, other_cash, exits, segments)
    diff_units = other_units.subtract(base_units, fill_value=0.0)
    diff_value, diff_missing = _open_value(
        diff_units, other_cash - base_cash, exits, segments
    )
    if not np.isnan(base_nav) and not np.isnan(relaxed_nav):
        if not np.isclose(diff_value, relaxed_nav - base_nav, atol=1e-7, rtol=1e-10):
            raise ArithmeticError("paired quantity bridge does not reconcile")
    fees = fee_bridge(strict)
    extra = fees.floor_extra.sum()
    return dict(
        origin=origin,
        entry=entry,
        exit=exit_date,
        orders=len(orders),
        known_limit_blocks=int(orders.status.eq("at_open_limit").sum()),
        unknown_limit_blocks=int(orders.status.eq("unknown_open_limit").sum()),
        suspensions=int(orders.status.eq("suspended").sum()),
        strict_fills=int(orders.filled_units.ne(0).sum()),
        relaxed_fills=int(relaxed_orders.filled_units.ne(0).sum()),
        strict_unmarked=base_missing,
        relaxed_unmarked=relaxed_missing,
        strict_return=base_nav / initial_cash - 1,
        relaxed_return=relaxed_nav / initial_cash - 1,
        different_unmarked=diff_missing,
        relaxed_minus_strict=diff_value / initial_cash,
        strict_fees_yuan=fees.paid.sum(),
        strict_floor_extra_yuan=extra,
        strict_floor_min_cash_yuan=float(fees.floor_cash.min()),
        strict_floor_unfunded=bool(fees.floor_cash.min() < -1e-6),
    )
