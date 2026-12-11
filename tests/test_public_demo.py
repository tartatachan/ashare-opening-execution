import gzip
import hashlib
import json

import numpy as np
import pandas as pd

from public_demo.__main__ import load_fixture, reversal_targets, run
from public_demo.sample import MANIFEST, SAMPLE, generate


def test_sample_can_be_regenerated(tmp_path):
    generate(tmp_path)
    new_bytes = gzip.decompress((tmp_path / SAMPLE.name).read_bytes())
    assert new_bytes == gzip.decompress(SAMPLE.read_bytes())
    assert (tmp_path / MANIFEST.name).read_bytes() == MANIFEST.read_bytes()
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["sha256_uncompressed"] == hashlib.sha256(new_bytes).hexdigest()
    assert manifest["synthetic"]


def test_panel_coverage_and_prices():
    market = load_fixture()
    assert market.shape[0] == 12_600
    assert not market.duplicated(["date", "code"]).any()
    assert market.code.str.fullmatch(r"SIM\d{3}").all()
    assert market.code.nunique() == 50
    assert market.groupby("code").date.nunique().eq(252).all()
    assert market.date.dt.year.eq(2000).all()
    assert (market.low <= market[["open", "close"]].min(axis=1)).all()
    assert (market.high >= market[["open", "close"]].max(axis=1)).all()
    assert market.loc[market.is_suspended.eq(1), "volume"].eq(0).all()


def test_close_targets_are_invariant_to_later_quotes():
    market = load_fixture()
    original = reversal_targets(market)
    cutoff = original.date.unique()[4]
    market.loc[market.date.gt(cutoff) & market.code.eq("SIM001"), "adj_close"] *= 1.5
    replay = reversal_targets(market)
    pd.testing.assert_frame_equal(
        replay[replay.date.le(cutoff)], original[original.date.le(cutoff)]
    )
    assert original.groupby("date").code.nunique().eq(10).all()


def test_demo_orders_and_cash_reconcile(tmp_path):
    summary = run(tmp_path)
    dates = ["date", "signal_date"]
    orders = pd.read_csv(tmp_path / "orders.csv", parse_dates=dates)
    days = pd.read_csv(tmp_path / "daily.csv", parse_dates=["date"]).set_index("date")
    positions = pd.read_csv(tmp_path / "positions.csv", parse_dates=["date"])
    calendar = pd.Series(np.arange(len(days)), index=days.index)
    assert summary["orders"] == len(orders) == 186
    assert (
        calendar[orders.date].to_numpy().tolist()
        == (calendar[orders.signal_date].to_numpy() + 1).tolist()
    )
    assert {"suspended", "at_open_limit", "partially_filled_cash"} <= set(orders.status)
    assert (
        orders.loc[orders.status.isin(["suspended", "at_open_limit"]), "filled_units"]
        .eq(0)
        .all()
    )
    cash_flows = (
        orders.groupby("date")[["signed_amount", "commission", "sell_tax", "impact"]]
        .sum()
        .sum(axis=1)
    )
    inferred_cash = 1_000_000 - cash_flows.reindex(days.index, fill_value=0).cumsum()
    stock = positions.groupby("date").value.sum().reindex(days.index, fill_value=0)
    np.testing.assert_allclose(days.cash, inferred_cash, rtol=0, atol=1e-5)
    np.testing.assert_allclose(days.equity, days.cash + stock, rtol=0, atol=1e-5)
