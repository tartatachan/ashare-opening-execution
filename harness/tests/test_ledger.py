"""Small hand-calculable markets. A date in a target table always means signal close."""

import unittest

import numpy as np
import pandas as pd

from harness import CostModel, backtest, decile_weights, rank_ic


FREE = CostModel(commission=0, sell_tax=0, impact=0)


def panel(dates, prices):
    rows = []
    for code, path in prices.items():
        for day, (opening, closing) in zip(dates, path, strict=True):
            rows.append(
                (day, code, opening, closing, 1.0, closing, 4000.0, False, False, False)
            )
    return pd.DataFrame(
        rows,
        columns=[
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
        ],
    )


def weights(rows):
    return pd.DataFrame(rows, columns=["date", "code", "weight"])


class TestLedger(unittest.TestCase):
    def test_compound_without_rebalance(self):
        dates = pd.date_range("2020-01-01", periods=4)
        market = panel(
            dates,
            {
                "A": [
                    (100.0, 100.0),
                    (100.0, 101.0),
                    (101.0, 102.01),
                    (102.01, 103.0301),
                ]
            },
        )
        book = backtest(
            market,
            weights=weights([(dates[0], "A", 1.0)]),
            cost_model=FREE,
            initial_cash=100.0,
        )
        np.testing.assert_allclose(
            book.daily.nav, [1.0, 1.01, 1.0201, 1.030301], rtol=1e-15
        )
        np.testing.assert_allclose(book.daily.one_way_turnover, [0.0, 0.5, 0.0, 0.0])
        self.assertEqual(list(book.orders.date), [dates[1]])

    def test_perfect_decile_signal_and_signed_book(self):
        dates = pd.date_range("2020-01-01", periods=2)
        codes = list("ABCDEFGHIJ")
        market = panel(
            dates,
            {c: [(10.0, 10.0), (10.0, 9.6 + k * 0.1)] for k, c in enumerate(codes)},
        )
        score = pd.Series(range(10), index=codes, name="score")
        # Short A returns +4%, long J returns +5%; half capital in each gives +4.5%.
        allowed = market.loc[market.date == dates[1]].set_index("code")
        labels = allowed.close / allowed.open - 1
        self.assertAlmostEqual(rank_ic(score, labels), 1.0)
        signal = score.rename_axis("code").reset_index().assign(date=dates[0])
        book = backtest(market, signal=signal, cost_model=FREE, initial_cash=100.0)
        self.assertAlmostEqual(book.daily.nav.iloc[-1], 1.045)
        self.assertEqual(list(book.orders.signed_amount), [-50.0, 50.0])
        self.assertEqual(book.daily.one_way_turnover.iloc[-1], 0.5)
        self.assertTrue(np.isnan(rank_ic(score * 0, labels)))
        self.assertAlmostEqual(
            rank_ic(score.iloc[1:], labels.loc[["A", "B", "D"]]), 1.0
        )

    def test_limit_open_blocks_both_directions_and_no_carry(self):
        dates = pd.date_range("2020-01-01", periods=3)
        market = panel(dates, {"A": [(10.0, 10.0)] * 3, "B": [(20.0, 20.0)] * 3})
        market.loc[
            (market.date == dates[1]) & (market.code == "A"), "is_open_limit_up"
        ] = True
        market.loc[
            (market.date == dates[1]) & (market.code == "B"), "is_open_limit_down"
        ] = True
        book = backtest(
            market,
            weights=weights([(dates[0], "A", 0.5), (dates[0], "B", -0.5)]),
            cost_model=FREE,
        )
        self.assertEqual(list(book.orders.status), ["at_open_limit"] * 2)
        np.testing.assert_array_equal(book.daily.rejected_orders, [0, 2, 0])
        np.testing.assert_array_equal(book.daily.nav, 1.0)
        self.assertTrue(book.positions.empty)

    def test_suspension_resume_and_fresh_order_required(self):
        dates = pd.date_range("2020-01-01", periods=4)
        market = panel(
            dates, {"A": [(10.0, 10.0), (10.0, 12.0), (np.nan, 999.0), (13.0, 15.0)]}
        )
        market.loc[market.date == dates[2], "is_suspended"] = True
        target = weights([(dates[0], "A", 1.0), (dates[1], "A", 0.0)])
        book = backtest(market, weights=target, cost_model=FREE, initial_cash=100.0)
        np.testing.assert_allclose(book.daily.equity, [100.0, 120.0, 120.0, 150.0])
        np.testing.assert_allclose(book.positions.mark, [12.0, 12.0, 15.0])
        self.assertEqual(list(book.orders.status), ["filled", "suspended"])
        renewed = pd.concat([target, weights([(dates[2], "A", 0.0)])])
        new_book = backtest(
            market, weights=renewed, cost_model=FREE, initial_cash=100.0
        )
        self.assertAlmostEqual(new_book.daily.equity.iloc[-1], 130.0)
        self.assertAlmostEqual(new_book.orders.signed_amount.iloc[-1], -130.0)

    def test_three_cost_components_sell_side_and_known_vol(self):
        dates = pd.date_range("2020-01-01", periods=23)
        moves = [0.1, -0.1] * 10
        close = [100.0]
        for r in moves:
            close.append(close[-1] * (1 + r))
        close.extend([close[-1], close[-1]])
        market = panel(dates, {"A": [(p, p) for p in close]})
        target = weights([(dates[20], "A", 0.1), (dates[21], "A", 0.0)])
        book = backtest(market, weights=target, initial_cash=10000.0)
        # 20 alternating +/-10% returns, sample sd sqrt(.20/19). Trade buys 1000;
        # ADV=4000. On sale window drops one +10% and adds 0 (mean=-0.005).
        buy_slip = 1000 * 0.1 * np.sqrt(0.20 / 19) * 0.5
        sell_slip = 1000 * 0.1 * np.sqrt((0.19 - 20 * 0.005**2) / 19) * 0.5
        np.testing.assert_allclose(book.orders.commission, [0.25, 0.25])
        np.testing.assert_allclose(book.orders.sell_tax, [0.0, 0.5])
        np.testing.assert_allclose(book.orders.impact, [buy_slip, sell_slip])
        self.assertAlmostEqual(book.daily.cost.sum(), 1.0 + buy_slip + sell_slip)
        self.assertAlmostEqual(
            book.daily.equity.iloc[-1], 10000.0 - 1.0 - buy_slip - sell_slip
        )
        # A change to the execution day's volume cannot alter today's fee.
        market.loc[market.date == dates[21], "amount"] *= 1e6
        other = backtest(market, weights=target, initial_cash=10000.0)
        self.assertEqual(book.orders.impact.iloc[0], other.orders.impact.iloc[0])

    def test_no_warmup_no_fill_for_positive_impact(self):
        dates = pd.date_range("2020-01-01", periods=2)
        data = panel(dates, {"A": [(1.0, 1.0)] * 2})
        book = backtest(data, weights=weights([(dates[0], "A", 1.0)]))
        self.assertEqual(list(book.orders.status), ["missing_cost_history"])

    def test_missing_or_unknown_quote(self):
        dates = pd.date_range("2020-01-01", periods=2)
        for field, reason in [
            ("is_open_limit_up", "unknown_open_limit"),
            ("open", "missing_open"),
        ]:
            with self.subTest(field=field):
                data = panel(dates, {"A": [(1.0, 1.0)] * 2})
                if field == "is_open_limit_up":
                    data[field] = data[field].astype("boolean")
                data.loc[data.date == dates[1], field] = (
                    pd.NA if field.startswith("is_") else np.nan
                )
                book = backtest(
                    data, weights=weights([(dates[0], "A", 1.0)]), cost_model=FREE
                )
                self.assertEqual(list(book.orders.status), [reason])
        data = panel(dates, {"A": [(1.0, 1.0)] * 2, "B": [(1.0, 1.0)] * 2})
        book = backtest(
            data.drop(index=1), weights=weights([(dates[0], "A", 1.0)]), cost_model=FREE
        )
        self.assertEqual(list(book.orders.status), ["missing_quote"])

    def test_lost_position_and_calendar_gap_fail_closed(self):
        dates = pd.date_range("2020-01-01", periods=3)
        data = panel(dates, {"A": [(1.0, 1.0)] * 3, "B": [(1.0, 1.0)] * 3})
        target = weights([(dates[0], "A", 1.0)])
        with self.assertRaisesRegex(ValueError, "held security"):
            backtest(data.drop(index=2), weights=target, cost_model=FREE)
        with self.assertRaisesRegex(ValueError, "session dates"):
            backtest(
                data[data.date != dates[1]],
                weights=target,
                cost_model=FREE,
                trading_calendar=dates,
            )

    def test_split_equivalence_and_no_close_lookahead(self):
        dates = pd.date_range("2020-01-01", periods=3)
        # Two-for-one share split: buy at signal-day-equivalent 100, sell at 108.
        data = panel(dates, {"A": [(100.0, 100.0), (50.0, 55.0), (54.0, 52.0)]})
        data.loc[data.date >= dates[1], "open_adj_factor"] = 2.0
        data["adj_close"] = data.close * data.open_adj_factor
        target = weights([(dates[0], "A", 1.0), (dates[1], "A", 0.0)])
        book = backtest(data, weights=target, cost_model=FREE, initial_cash=100.0)
        np.testing.assert_allclose(book.daily.nav, [1.0, 1.10, 1.08])
        np.testing.assert_allclose(book.orders.signed_amount, [100.0, -108.0])
        data.loc[data.date == dates[1], ["close", "adj_close"]] *= 3
        perturbed = backtest(data, weights=target, cost_model=FREE, initial_cash=100.0)
        self.assertEqual(
            book.orders.signed_amount.iloc[0], perturbed.orders.signed_amount.iloc[0]
        )

    def test_replay_determinism_and_overnight_gap(self):
        dates = pd.date_range("2020-01-01", periods=3)
        data = panel(
            dates,
            {"A": [(10.0, 10.0), (12.0, 12.0), (11.0, 11.0)], "B": [(5.0, 5.0)] * 3},
        )
        target = weights(
            [(dates[0], "A", 0.5), (dates[0], "B", -0.5), (dates[1], "B", -0.4)]
        )
        outputs = [
            backtest(
                data.sample(frac=1, random_state=i),
                weights=target,
                cost_model=FREE,
                initial_cash=100.0,
            )
            for i in range(3)
        ]
        # Close order for five units A, paid at 12 the next morning = 60.
        entry = outputs[0].orders.query("code == 'A'").iloc[0]
        self.assertEqual(entry.signed_amount, 60.0)
        for candidate in outputs[1:]:
            for table in ["daily", "orders", "positions"]:
                pd.testing.assert_frame_equal(
                    getattr(outputs[0], table),
                    getattr(candidate, table),
                    check_exact=True,
                )

    def test_opening_gap_cash_constrained_fill(self):
        dates = pd.date_range("2020-01-01", periods=2)
        data = panel(dates, {"A": [(10.0, 10.0), (12.0, 12.0)]})
        book = backtest(
            data,
            weights=weights([(dates[0], "A", 1.0)]),
            initial_cash=100.0,
            cost_model=FREE,
        )
        self.assertEqual(book.orders.status.iloc[0], "partially_filled_cash")
        self.assertEqual(book.orders.requested_units.iloc[0], 10.0)
        self.assertAlmostEqual(book.orders.filled_units.iloc[0], 100.0 / 12.0)
        self.assertAlmostEqual(book.daily.cash.iloc[-1], 0.0)
        self.assertAlmostEqual(book.daily.equity.iloc[-1], 100.0)

    def test_commission_and_nonlinear_impact_use_partial_fill_size(self):
        dates = pd.date_range("2020-01-01", periods=22)
        prices = [100.0]
        for r in [0.1, -0.1] * 10:
            prices.append(prices[-1] * (1 + r))
        prices.append(prices[-1] * 2)
        data = panel(
            dates,
            {"A": [(p, p) for p in prices], "B": [(2 * p, 2 * p) for p in prices]},
        )
        # At the doubled open each name would spend the full starting budget; each buys
        # 250 when available cash = 500 of principal plus fees at that fill size.
        sigma = np.sqrt(0.20 / 19)
        fill_impact = 0.1 * sigma * np.sqrt(250 / 4000) * 250
        budget = 500 * 1.00025 + 2 * fill_impact
        # Request one half of the budget in each asset; the fill ratio is common.
        book = backtest(
            data,
            weights=weights([(dates[20], "A", 0.5), (dates[20], "B", 0.5)]),
            initial_cash=budget,
        )
        np.testing.assert_allclose(book.orders.signed_amount, [250.0, 250.0])
        np.testing.assert_allclose(book.orders.impact, [fill_impact, fill_impact])
        np.testing.assert_allclose(book.orders.commission, [0.0625, 0.0625])
        np.testing.assert_allclose(
            book.orders.filled_units / book.orders.requested_units, 250 / budget
        )
        self.assertTrue(book.orders.status.eq("partially_filled_cash").all())
        self.assertAlmostEqual(book.daily.cash.iloc[-1], 0.0)

    def test_failed_sale_cannot_fund_buys(self):
        dates = pd.date_range("2020-01-01", periods=3)
        data = panel(dates, {"A": [(10.0, 10.0)] * 3, "B": [(10.0, 10.0)] * 3})
        data.loc[(data.code == "A") & (data.date == dates[2]), "is_suspended"] = True
        target = weights([(dates[0], "A", 1.0), (dates[1], "B", 1.0)])
        book = backtest(data, weights=target, cost_model=FREE, initial_cash=100.0)
        on_day = book.orders[book.orders.date == dates[2]].set_index("code")
        self.assertEqual(on_day.at["A", "status"], "suspended")
        self.assertEqual(on_day.at["B", "status"], "insufficient_cash")
        self.assertEqual(on_day.filled_units.abs().sum(), 0.0)
        self.assertEqual(book.daily.cash.iloc[-1], 0.0)
        self.assertEqual(book.positions.iloc[-1]["code"], "A")

    def test_unlocated_shorts_are_research_only(self):
        dates = pd.date_range("2020-01-01", periods=2)
        data = panel(dates, {"A": [(10.0, 10.0)] * 2})
        short = weights([(dates[0], "A", -0.5)])
        with self.assertRaisesRegex(ValueError, "negative target"):
            backtest(data, weights=short, book_mode="long_only", cost_model=FREE)
        spread = backtest(data, weights=short, cost_model=FREE, initial_cash=100.0)
        self.assertEqual(spread.book_mode, "research_spread")
        self.assertEqual(spread.positions.value.iloc[-1], -50.0)

    def test_ties_share_boundary_weight_without_code_preference(self):
        score = pd.DataFrame(
            {
                "date": "2020-01-02",
                "code": [str(i) for i in range(20)],
                "score": [0.0] * 10 + [1.0] * 10,
            }
        )
        # Each side selects two decile seats from ten tied names. Split .5 equally.
        w = decile_weights(score).set_index("code").weight
        np.testing.assert_allclose(w.loc[[str(i) for i in range(10)]], -0.05)
        np.testing.assert_allclose(w.loc[[str(i) for i in range(10, 20)]], 0.05)
        self.assertAlmostEqual(w.abs().sum(), 1.0)
