"""Close-stamped targets, next-session open fills, close marks in total-return units."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostModel:
    commission: float = 0.00025
    sell_tax: float = 0.0005
    impact: float = 0.1

    def __post_init__(self):
        values = np.array([self.commission, self.sell_tax, self.impact])
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("cost parameters must be non-negative and finite")


@dataclass
class Ledger:
    daily: pd.DataFrame
    orders: pd.DataFrame
    positions: pd.DataFrame
    book_mode: str
    claims: pd.DataFrame = field(default_factory=pd.DataFrame)


def rank_ic(scores, labels):
    """Spearman correlation on paired finite values. Constants give an undefined IC."""
    pairs = pd.concat([scores.rename("score"), labels.rename("label")], axis=1)
    pairs = pairs.replace([np.inf, -np.inf], np.nan).dropna()
    if len(pairs) < 2 or pairs.nunique().min() < 2:
        return np.nan
    ranks = pairs.rank(method="average")
    return ranks.score.corr(ranks.label)


def _table(frame, required):
    if missing := set(required).difference(frame.columns):
        raise ValueError(f"missing input columns: {sorted(missing)}")
    frame = frame.loc[:, required].copy()
    frame["date"] = pd.to_datetime(frame.date, errors="raise")
    if frame[["date", "code"]].isna().any().any():
        raise ValueError("missing date or code")
    if (frame.date != frame.date.dt.normalize()).any() or frame.date.dt.tz is not None:
        raise ValueError("provide timezone-naive session dates without clock times")
    frame["code"] = frame.code.astype(str)
    if frame.duplicated(["date", "code"]).any():
        raise ValueError("duplicate date/code")
    return frame


def decile_weights(signal):
    """Allocate tail seats uniformly across equal boundary scores; no ticker tie-break."""
    signal = _table(signal, ["date", "code", "score"]).sort_values(
        ["date", "score", "code"]
    )
    parts = []
    for day, group in signal.groupby("date", sort=True):
        good = group.loc[np.isfinite(group.score)]
        n = len(good) // 10
        if not n:
            raise ValueError(f"need ten finite scores at {day.date()}")
        if good.score.nunique() < 2:
            raise ValueError(f"constant scores at {day.date()}")
        scores = good.score
        low_cut, high_cut = scores.iloc[n - 1], scores.iloc[-n]
        below, above = scores.lt(low_cut), scores.gt(high_cut)
        low_tie, high_tie = scores.eq(low_cut), scores.eq(high_cut)
        bottom = below.astype(float) + low_tie * ((n - below.sum()) / low_tie.sum())
        top = above.astype(float) + high_tie * ((n - above.sum()) / high_tie.sum())
        weight = (top - bottom) * (0.5 / n)
        parts.append(good.assign(weight=weight).loc[weight.ne(0)])
    if not parts:
        return pd.DataFrame(columns=["date", "code", "weight"])
    return pd.concat(parts)[["date", "code", "weight"]]


def _cost_inputs(panel, sessions):
    # Inputs on row t are consumed solely by orders formed after close t.
    panel = panel.sort_values(["code", "date"], ignore_index=True)
    session_index = pd.Series(range(len(sessions)), index=sessions)
    session_numbers = panel.date.map(session_index)
    groups = panel.code
    prices = panel.adj_close.where(panel.adj_close.gt(0) & np.isfinite(panel.adj_close))
    prior = prices.groupby(groups, sort=False).shift()
    ret = (
        prices.div(prior)
        .sub(1)
        .where(session_numbers.groupby(groups, sort=False).diff().eq(1))
    )
    amount = panel.amount.where(panel.amount.ge(0) & np.isfinite(panel.amount))
    roll = dict(window=20, min_periods=20)
    sigma = ret.groupby(groups, sort=False).rolling(**roll).std(ddof=1).droplevel(0)
    adv = amount.groupby(groups, sort=False).rolling(**roll).mean().droplevel(0)
    complete_window = session_numbers.groupby(groups, sort=False).diff(19).eq(19)
    panel["sigma20"] = sigma.where(complete_window)
    panel["adv20"] = adv.where(complete_window)
    return panel


def _cash_fill_fraction(available, linear_cost, full_impact):
    """Solve f * (notional + commission) + f**1.5 * full impact <= available."""
    if linear_cost + full_impact <= available:
        return 1.0
    if available <= 0:
        return 0.0
    if full_impact == 0:
        return available / linear_cost
    lower, upper = 0.0, 1.0
    for _ in range(56):
        trial = (lower + upper) / 2
        if trial * linear_cost + trial**1.5 * full_impact <= available:
            lower = trial
        else:
            upper = trial
    return lower


def backtest(
    panel,
    signal=None,
    weights=None,
    cost_model=CostModel(),
    initial_cash=1e6,
    trading_calendar=None,
    book_mode="research_spread",
    exit_policy="strict",
    verified_exits=None,
):
    """Run a daily ledger. Weights on each supplied date replace the entire target book."""
    flags = ["is_suspended", "is_open_limit_up", "is_open_limit_down"]
    columns = [
        "date",
        "code",
        "open",
        "close",
        "open_adj_factor",
        "adj_close",
        "amount",
        *flags,
    ]
    quotes = _table(panel, columns)
    if quotes.empty or not np.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("require nonempty panel and positive finite initial cash")
    for flag in flags:
        if not quotes[flag].dropna().isin([True, False]).all():
            raise ValueError(f"{flag} must contain boolean, 0, 1 or missing")
        quotes[flag] = quotes[flag].astype("boolean")
    if weights is None and signal is None:
        raise ValueError("provide close-stamped score or weight rows")
    targets = (
        decile_weights(signal)
        if weights is None
        else _table(weights, ["date", "code", "weight"])
    )
    if book_mode not in {"long_only", "research_spread"}:
        raise ValueError("unknown book mode")
    if exit_policy not in {"strict", "pending_claims"}:
        raise ValueError("unknown exit policy")
    if exit_policy == "pending_claims" and (
        book_mode != "long_only" or verified_exits is None
    ):
        raise ValueError(
            "pending claims require long_only and an explicit verified_exits mapping"
        )
    if exit_policy == "strict" and verified_exits is not None:
        raise ValueError("verified_exits requires pending_claims policy")
    exits = {
        str(code): pd.Timestamp(stamp) for code, stamp in (verified_exits or {}).items()
    }
    if any(
        pd.isna(d) or d.tzinfo is not None or d != d.normalize() for d in exits.values()
    ):
        raise ValueError("require valid timezone-naive exit dates without clock times")
    if book_mode == "long_only" and (targets.weight < 0).any():
        raise ValueError("negative target in long-only book")
    if (
        not np.isfinite(targets.weight).all()
        or targets.weight.abs().groupby(targets.date).sum().gt(1 + 1e-12).any()
    ):
        raise ValueError("require finite weights and gross exposure at most one")
    sessions = pd.DatetimeIndex(quotes.date.unique()).sort_values()
    if trading_calendar is not None and not sessions.as_unit("ns").equals(
        pd.DatetimeIndex(pd.to_datetime(trading_calendar)).as_unit("ns")
    ):
        raise ValueError(
            "panel session dates differ from the supplied exchange calendar"
        )
    if not targets.date.isin(sessions).all():
        raise ValueError("targets outside session calendar")
    targets = {day: g.set_index("code").weight for day, g in targets.groupby("date")}
    if cost_model.impact:
        quotes = _cost_inputs(quotes, sessions)
    else:
        quotes["adv20"], quotes["sigma20"] = np.nan, np.nan

    cash = prev_equity = float(initial_cash)
    units, marks = {}, {}
    pending = []
    claims, daily_claims = [], []
    pending_reference_amount = 0.0
    last_mark_dates = {}
    records, orders, positions = [], [], []
    for day, group in quotes.sort_values(["date", "code"]).groupby("date", sort=False):
        market = group.set_index("code")
        wanted = targets.get(day)
        active = set(units)
        active.update(row[1] for row in pending)
        if wanted is not None:
            active.update(wanted.index[wanted != 0])
        # Lookup cost scales with the union of holdings, orders and nonzero targets.
        relevant = market.loc[market.index.isin(active)]
        rows = {row.Index: row for row in relevant.itertuples()}
        buy = sell = commission = tax = impact = 0.0
        rejected = 0
        executable = []
        for stamp, code, delta, sigma, adv in pending:
            row = rows.get(code)
            if code in exits and day >= exits[code]:
                reason = "verified_venue_exit"
            elif row is None:
                reason = "missing_quote"
            elif pd.isna(row.is_suspended):
                reason = "unknown_suspension"
            elif row.is_suspended:
                reason = "suspended"
            elif pd.isna(row.is_open_limit_up) or pd.isna(row.is_open_limit_down):
                reason = "unknown_open_limit"
            elif row.is_open_limit_up or row.is_open_limit_down:
                reason = "at_open_limit"
            elif not np.isfinite(row.open) or row.open <= 0:
                reason = "missing_open"
            elif not np.isfinite(row.open_adj_factor) or row.open_adj_factor <= 0:
                reason = "missing_open_factor"
            elif cost_model.impact and not (
                np.isfinite(adv) and adv > 0 and np.isfinite(sigma)
            ):
                reason = "missing_cost_history"
            else:
                reason = ""
            if reason:
                rejected += 1
                orders.append(
                    (stamp, day, code, delta, reason, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0)
                )
                continue
            adj_open = row.open * row.open_adj_factor
            full_amount = abs(delta * adj_open)
            full_impact = (
                full_amount * cost_model.impact * sigma * np.sqrt(full_amount / adv)
                if cost_model.impact
                else 0.0
            )
            executable.append((stamp, code, delta, adj_open, full_amount, full_impact))

        # Only executable sales fund the simultaneous opening basket. All executable
        # buys receive the same fill fraction, including buy-to-cover orders.
        proceeds = sum(
            value * (1 - cost_model.commission - cost_model.sell_tax) - slip
            for _, _, delta, _, value, slip in executable
            if delta < 0
        )
        available = cash + proceeds
        cash_tolerance = np.finfo(float).eps * prev_equity * max(10, len(executable))
        if available < -cash_tolerance:
            raise ArithmeticError(
                f"sale costs exceed opening cash and sale proceeds at {day.date()}"
            )
        buy_principal = sum(
            value for _, _, delta, _, value, _ in executable if delta > 0
        )
        linear_cost = buy_principal * (1 + cost_model.commission)
        full_buy_impact = sum(
            slip for _, _, delta, _, _, slip in executable if delta > 0
        )
        buy_fraction = _cash_fill_fraction(
            max(available, 0.0), linear_cost, full_buy_impact
        )
        for stamp, code, delta, adj_open, full_amount, full_impact in sorted(
            executable, key=lambda r: (r[2] > 0, r[1])
        ):
            fraction = buy_fraction if delta > 0 else 1.0
            filled = delta * fraction
            value = full_amount * fraction
            signed = filled * adj_open
            fee = value * cost_model.commission
            duty = max(-signed, 0) * cost_model.sell_tax
            slip = full_impact * fraction**1.5
            cash -= signed + fee + duty + slip
            if filled != 0:
                next_units = units.get(code, 0.0) + filled
                if next_units == 0:
                    units.pop(code, None)
                    marks.pop(code, None)
                    last_mark_dates.pop(code, None)
                else:
                    units[code] = next_units
            status = "filled"
            if fraction == 0:
                status = "insufficient_cash"
                rejected += 1
            elif fraction < 1:
                status = "partially_filled_cash"
            buy += max(signed, 0)
            sell += max(-signed, 0)
            commission += fee
            tax += duty
            impact += slip
            orders.append(
                (
                    stamp,
                    day,
                    code,
                    delta,
                    status,
                    adj_open,
                    signed,
                    fee,
                    duty,
                    slip,
                    filled,
                )
            )

        if cash < -cash_tolerance:
            raise ArithmeticError(f"unfunded opening fills at {day.date()}")
        cash = max(0.0, cash)
        marked = []
        transferred = 0.0
        for code in sorted(units):
            row = rows.get(code)
            # No fill and no cash on removal from the listed universe. A surviving claim
            # is carried in the memo register at its last reference mark, outside liquid NAV.
            if row is None and code in exits and day >= exits[code]:
                qty = units.pop(code)
                if qty <= 0:
                    raise ArithmeticError(
                        f"pending claim requires positive units: {code}"
                    )
                last_mark = marks.pop(code)
                reference = qty * last_mark
                claims.append(
                    (
                        day,
                        code,
                        exits[code],
                        qty,
                        last_mark_dates.pop(code),
                        last_mark,
                        reference,
                        0.0,
                    )
                )
                transferred += reference
                continue
            if row is None or pd.isna(row.is_suspended):
                raise ValueError(
                    f"missing held security or suspension status: {day.date()} {code}"
                )
            if not row.is_suspended:
                if not (
                    np.isfinite(row.adj_close)
                    and row.adj_close > 0
                    and np.isfinite(row.close)
                    and row.close > 0
                ):
                    raise ValueError(
                        f"missing close mark for held security: {day.date()} {code}"
                    )
                marks[code] = row.adj_close
                if exit_policy == "pending_claims":
                    last_mark_dates[code] = day
            if code not in marks:
                raise ValueError(
                    f"missing prior mark for suspended holding: {day.date()} {code}"
                )
            position_value = units[code] * marks[code]
            marked.append(position_value)
            positions.append((day, code, units[code], marks[code], position_value))
        end_equity = cash + sum(marked)
        pending_reference_amount += transferred
        if exit_policy == "pending_claims":
            daily_claims.append((transferred, pending_reference_amount))
        if (
            not np.isfinite(end_equity)
            or end_equity < 0
            or (end_equity == 0 and not claims)
        ):
            raise ArithmeticError(f"insolvent book at {day.date()}")
        fees = commission + tax + impact
        gross_return = (
            (end_equity + fees) / prev_equity - 1 if prev_equity > 0 else np.nan
        )
        net_return = end_equity / prev_equity - 1 if prev_equity > 0 else np.nan
        turnover = (buy + sell) / (2 * prev_equity) if prev_equity > 0 else np.nan
        records.append(
            (
                day,
                end_equity / initial_cash,
                end_equity,
                cash,
                gross_return,
                net_return,
                buy,
                sell,
                turnover,
                commission,
                tax,
                impact,
                fees,
                rejected,
            )
        )
        prev_equity = end_equity
        pending = []
        if wanted is None or day == sessions[-1]:
            continue
        for code in sorted(set(units).union(wanted.index[wanted != 0])):
            weight = wanted.get(code, 0.0)
            row = rows.get(code)
            if row is None:
                raise ValueError(
                    f"target absent from signal-day quotes: {day.date()} {code}"
                )
            if code in exits and day >= exits[code] and weight != 0:
                raise ValueError(f"nonzero target after verified venue exit: {code}")
            price = marks.get(code, row.adj_close)
            if not np.isfinite(price) or price <= 0:
                raise ValueError(
                    f"target missing a signal-day close mark: {day.date()} {code}"
                )
            target_units = (end_equity * weight) / price
            delta = target_units - units.get(code, 0.0)
            if delta != 0:
                pending.append((day, code, delta, row.sigma20, row.adv20))
    daily = pd.DataFrame(
        records,
        columns=[
            "date",
            "nav",
            "equity",
            "cash",
            "gross_return",
            "net_return",
            "buy_amount",
            "sell_amount",
            "one_way_turnover",
            "commission",
            "sell_tax",
            "impact",
            "cost",
            "rejected_orders",
        ],
    )
    if exit_policy == "pending_claims":
        daily[["claims_transferred_reference", "pending_reference_amount"]] = (
            daily_claims
        )
    return Ledger(
        daily,
        pd.DataFrame(
            orders,
            columns=[
                "signal_date",
                "date",
                "code",
                "requested_units",
                "status",
                "adj_open",
                "signed_amount",
                "commission",
                "sell_tax",
                "impact",
                "filled_units",
            ],
        ),
        pd.DataFrame(positions, columns=["date", "code", "units", "mark", "value"]),
        book_mode,
        pd.DataFrame(
            claims,
            columns=[
                "transfer_date",
                "code",
                "verified_exit_date",
                "adjusted_units",
                "last_mark_date",
                "last_adjusted_mark",
                "reference_amount",
                "cash_credited",
            ],
        ),
    )
