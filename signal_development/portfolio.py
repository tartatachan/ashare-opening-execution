import argparse
import json
import sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import backtest, CostModel
from signal_development.monthly_decisions import build_decisions

OUT = Path(__file__).resolve().parent / "results"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--updated",
        action="store_true",
        help="replay the same definitions against the expanded evidence",
    )
    cli.add_argument(
        "--pending",
        action="store_true",
        help="separately value liquid assets and log confirmed exits as unresolved claims",
    )
    args = cli.parse_args()
    if args.pending and not args.updated:
        cli.error("--pending requires --updated")
    panel_path = ROOT / (
        "data/execution_panel.parquet"
        if args.updated
        else "data/sh_sz_audit_panel.parquet"
    )
    output = OUT.with_name("results_updated") if args.updated else OUT
    if args.pending:
        output = OUT.with_name("liquid_account")
    output.mkdir(exist_ok=True)
    db = duckdb.connect()
    db.read_parquet(str(panel_path)).create_view("p")
    market = db.sql("""SELECT date,code,open,close,open_adj_factor,adj_close,amount,is_suspended,is_open_limit_up,is_open_limit_down
        FROM p WHERE date<DATE '2013-01-01'""").df()
    cal = sorted(market.date.unique())
    build_decisions(db)
    feats = db.sql("SELECT * FROM decisions ORDER BY date,code").df()
    exits = (
        dict(
            db.sql(
                "SELECT DISTINCT code,out_date FROM p WHERE out_date IS NOT NULL"
            ).fetchall()
        )
        if args.pending
        else {}
    )
    db.close()
    summaries = []
    curves = []
    reasons = []
    claims = []
    for strategy in ["equal_weight", "reversal", "low_vol", "amihud"]:
        w = feats[["date", "code"]].copy()
        if strategy == "equal_weight":
            w["weight"] = 1.0 / w.groupby("date").code.transform("count")
        else:
            weights = []
            for _, g in feats.groupby("date", sort=False):
                seats = max(1, len(g) // 10)
                cutoff = g[strategy].nlargest(seats).iat[-1]
                above = g[strategy] > cutoff
                tied = g[strategy] == cutoff
                weights.extend(
                    (
                        (
                            above
                            + (tied.astype(float) * (seats - above.sum()) / tied.sum())
                        )
                        / seats
                    ).tolist()
                )
            w["weight"] = weights
            w = w[w.weight > 0]
        for scenario, cost in [
            ("fixed_cost", CostModel()),
            ("no_fees", CostModel(0, 0, 0)),
        ]:
            try:
                book = backtest(
                    market,
                    weights=w,
                    cost_model=cost,
                    initial_cash=1e6,
                    trading_calendar=cal,
                    book_mode="long_only",
                    **(
                        {"exit_policy": "pending_claims", "verified_exits": exits}
                        if args.pending
                        else {}
                    ),
                )
            except (ValueError, ArithmeticError) as err:
                summaries.append(
                    dict(
                        strategy=strategy,
                        scenario=scenario,
                        status="unresolved",
                        detail=str(err),
                    )
                )
                continue
            nav = book.daily.nav.to_numpy()
            dd = nav / np.maximum.accumulate(np.r_[1.0, nav])[1:] - 1
            last = book.daily.iloc[-1]
            summaries.append(
                dict(
                    strategy=strategy,
                    scenario=scenario,
                    status="complete",
                    rebalances=w.date.nunique(),
                    nav=nav[-1],
                    net_return=nav[-1] - 1,
                    max_drawdown=dd.min(),
                    end_cash_yuan=last.cash,
                    end_open_value_yuan=last.equity - last.cash,
                    total_cost_yuan=book.daily.cost.sum(),
                    mean_daily_one_way_turnover=book.daily.one_way_turnover.mean(),
                    orders=len(book.orders),
                    blocked=book.daily.rejected_orders.sum(),
                )
            )
            if args.pending:
                summaries[-1].update(
                    pending_count=len(book.claims),
                    pending_last_mark_yuan=book.claims.reference_amount.sum(),
                )
                if not book.claims.empty:
                    claims.append(
                        book.claims.assign(strategy=strategy, scenario=scenario)
                    )
            curves.append(
                book.daily.assign(strategy=strategy, scenario=scenario)[
                    [
                        "date",
                        "strategy",
                        "scenario",
                        "nav",
                        "cash",
                        "cost",
                        "one_way_turnover",
                    ]
                ]
            )
            reasons.append(
                book.orders.groupby("status")
                .size()
                .rename("orders")
                .reset_index()
                .assign(strategy=strategy, scenario=scenario)
            )
    pd.DataFrame(summaries).to_csv(output / "portfolio.csv", index=False)
    if claims:
        pd.concat(claims).to_csv(output / "unsettled_claims.csv", index=False)
    if curves:
        pd.concat(curves).to_csv(output / "portfolio_daily.csv", index=False)
    if reasons:
        pd.concat(reasons).to_csv(output / "portfolio_order_states.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
