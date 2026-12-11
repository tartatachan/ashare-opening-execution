import argparse
import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"
SIGNALS = ("reversal", "low_vol", "amihud")
MASKS = ("labeled", "known_entry", "pass_entry")


def prepare(db, panel_path):
    db.read_parquet(str(panel_path)).create_view("p")
    db.execute("""CREATE TABLE cal AS SELECT date,row_number() OVER(ORDER BY date) idx,
        lead(date) OVER(ORDER BY date) d1,lead(date,2) OVER(ORDER BY date) d2
        FROM (SELECT DISTINCT date FROM p WHERE date BETWEEN DATE '2010-01-01' AND DATE '2012-12-31')""")
    db.execute("""CREATE TABLE research AS WITH raw AS (
        SELECT t.date,t.code,c.idx,c.d1,c.d2,t.price_segment,
            CASE WHEN t.is_suspended=false AND t.close>0 AND t.preclose>0 AND t.amount>0 THEN t.vendor_day_return END r,
            t.amount FROM p t JOIN cal c ON t.date=c.date), f AS (
        SELECT *,count(r) OVER w nr,idx-min(idx) OVER w span,
            1-exp(sum(ln(1+r)) OVER w) reversal,-stddev_samp(r) OVER w low_vol,
            avg(abs(r)/nullif(amount,0)) OVER w amihud FROM raw
            WINDOW w AS (PARTITION BY code,price_segment ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW))
        SELECT f.date,f.code,f.reversal,f.low_vol,f.amihud,
               CASE WHEN n1.is_suspended=false AND n2.is_suspended=false AND n1.open>0 AND n2.open>0
                   AND n1.price_segment=f.price_segment AND n2.price_segment=f.price_segment
                   AND n1.open_adj_factor>0 AND n2.open_adj_factor>0
                   THEN n2.open*n2.open_adj_factor/(n1.open*n1.open_adj_factor)-1 END AS label,
               n1.bound_status='known' known_entry,
               n1.bound_status='known' AND NOT n1.is_open_limit_up AND NOT n1.is_open_limit_down pass_entry
        FROM f LEFT JOIN p n1 ON n1.date=f.d1 AND n1.code=f.code
               LEFT JOIN p n2 ON n2.date=f.d2 AND n2.code=f.code
        WHERE f.nr=20 AND f.span=19 AND f.d2 IS NOT NULL""")
    return db.sql("""SELECT count(*) eligible_origin,count(label) labeled,
        count(label) FILTER(WHERE known_entry) known_entry,count(label) FILTER(WHERE pass_entry) pass_entry
        FROM research""").df()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--updated",
        action="store_true",
        help="replay the same definitions against the expanded evidence",
    )
    args = cli.parse_args()
    panel_path = ROOT / (
        "data/execution_panel.parquet"
        if args.updated
        else "data/sh_sz_audit_panel.parquet"
    )
    output = OUT.with_name("results_updated") if args.updated else OUT
    output.mkdir(exist_ok=True)
    db = duckdb.connect()
    db.execute("SET threads=3")
    db.execute("SET memory_limit='2GB'")
    coverage = prepare(db, panel_path)
    coverage.to_csv(output / "coverage.csv", index=False)
    daily = []
    for mask, expr in zip(MASKS, ["true", "known_entry", "pass_entry"]):
        # Average ranks = min-rank plus half the number of other tied names.
        ranks = ", ".join(
            f"rank() OVER(PARTITION BY date ORDER BY {v}) + (count(*) OVER(PARTITION BY date,{v})-1)/2.0 AS rk_{v}"
            for v in (*SIGNALS, "label")
        )
        stats = ", ".join(f"corr(rk_{v},rk_label) AS {v}" for v in SIGNALS)
        daily.append(
            db.sql(f"""WITH r AS (SELECT date,{ranks} FROM research WHERE label IS NOT NULL AND {expr})
          SELECT date,'{mask}' AS sample,count(*) AS names,{stats} FROM r GROUP BY date
          HAVING count(*)>=30 ORDER BY date""").df()
        )
    db.close()
    daily = pd.concat(daily, ignore_index=True)
    daily.to_csv(output / "daily_ic.csv", index=False)
    metrics = []
    for sig in SIGNALS:
        p = daily.pivot(index="date", columns="sample", values=sig)[
            list(MASKS)
        ].dropna()
        n = len(p)
        block = 20
        rng = np.random.default_rng(20261210)
        ix = (
            rng.integers(n, size=(2000, (n + block - 1) // block, 1)) + np.arange(block)
        ) % n
        ix = ix.reshape(2000, -1)[:, :n]
        p["pass_minus_labeled"] = p.pass_entry - p.labeled
        p["pass_minus_known"] = p.pass_entry - p.known_entry
        for field in p:
            vals = p[field].to_numpy()
            resampled = vals[ix].mean(1)
            lo, hi = np.quantile(resampled, [0.025, 0.975])
            family_lo, family_hi = np.quantile(
                resampled, [0.025 / len(SIGNALS), 1 - 0.025 / len(SIGNALS)]
            )
            metrics.append(
                [
                    sig,
                    field,
                    n,
                    vals.mean(),
                    np.median(vals),
                    lo,
                    hi,
                    family_lo,
                    family_hi,
                ]
            )
    out = pd.DataFrame(
        metrics,
        columns=[
            "signal",
            "sample",
            "matched_dates",
            "mean_rankic",
            "median_rankic",
            "lo95",
            "hi95",
            "three_signal_lo",
            "three_signal_hi",
        ],
    )
    out.to_csv(output / "metrics.csv", index=False)
    print(coverage.to_string(index=False))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
