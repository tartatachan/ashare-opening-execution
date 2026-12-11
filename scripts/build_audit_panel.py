"""Build a same-day, nullable SH/SZ market-data audit panel; never imputes eligibility."""

import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

import duckdb

from fetch_prices import ROOT, SNAP, MASTER_SHA, digest, verify, shard_metadata

DATA = ROOT / "data"
BULK = ROOT / "redteam/source/ashare_pit.duckdb"
BULK_SHA = "95601e2f1f5b62595a80e735a52da3a64c7446ebe7f8c984e3394b96f90e4778"


def main():
    DATA.mkdir(exist_ok=True)
    start = time.perf_counter()
    objects = shard_metadata()
    paths = [SNAP / Path(v["path"]).name for v in objects]
    if digest(BULK) != BULK_SHA or digest(SNAP / "security_master.csv") != MASTER_SHA:
        raise ValueError("unrecognized upstream snapshot")
    if any(not verify(p, v) for p, v in zip(paths, objects, strict=True)):
        raise ValueError("price-limit fragment hash mismatch")
    with tempfile.TemporaryDirectory(dir=DATA) as scratch:
        db = duckdb.connect(str(Path(scratch) / "work.db"))
        db.execute("SET threads=2")
        db.execute("SET preserve_insertion_order=false")
        db.execute("SET memory_limit='3GB'")
        db.execute(f"ATTACH '{BULK.as_posix()}' AS raw (READ_ONLY)")
        db.read_parquet([str(p) for p in paths]).create_view("hf")
        db.read_csv(str(SNAP / "security_master.csv"), all_varchar=True).create_view(
            "directory"
        )
        db.execute("""CREATE TABLE names AS SELECT upper(substr(code,4)||'.'||left(code,2)) code,
          (CASE left(code,2) WHEN 'sh' THEN 'CN:SSE:' WHEN 'sz' THEN 'CN:SZSE:' END)||substr(code,4) security_id,
          ipoDate::DATE ipo_date,outDate::DATE out_date FROM directory WHERE type='1'""")
        for query in [
            "select code from names group by code having count(*)>1",
            "select security_id,trade_date from raw.bars group by all having count(*)>1",
            "select calendar_date from raw.trade_calendar group by all having count(*)>1",
        ]:
            if db.execute(query + " LIMIT 1").fetchone():
                raise ValueError("upstream table does not have unique keys")
        if db.sql(
            "select count(*) from raw.security_master m join names n using(security_id) where n.code<>upper(substr(m.baostock_code,4)||'.'||left(m.baostock_code,2))"
        ).fetchone()[0]:
            raise ValueError("security code mapping failed")
        dates = db.sql(
            "select min(trade_date),max(trade_date) from raw.bars"
        ).fetchone()
        db.execute(
            """CREATE TABLE sessions AS SELECT calendar_date d FROM raw.trade_calendar
            WHERE is_trading_day=1 AND calendar_date BETWEEN ? AND ?""",
            dates,
        )
        db.execute("""CREATE TABLE bounds AS SELECT DISTINCT code,date::DATE d,
            round(high_limit*100)::BIGINT up,round(low_limit*100)::BIGINT dn,
            round(open*100)::BIGINT source_open FROM hf""")
        if db.sql(
            "select code,d from bounds group by all having count(*)>1 limit 1"
        ).fetchone():
            raise ValueError("conflicting HF quotes on the same security/date")
        db.execute("""CREATE TABLE classified AS WITH base AS (
          SELECT s.d AS date,n.code,n.ipo_date,n.out_date,b.security_id IS NOT NULL bar_present,
            b.open,b.high,b.low,b.close,b.preclose,b.volume,b.amount,b.tradestatus,b.isST,
            CASE WHEN b.tradestatus IN (0,1) THEN b.tradestatus=0 END is_suspended,
            CASE WHEN b.tradestatus=1 AND b.preclose>0 AND b.close>0 THEN b.close/b.preclose-1 END vendor_day_return,
            h.up/100.0 high_limit,h.dn/100.0 low_limit,h.source_open IS NOT NULL has_external_open,
            round(b.open*100)::BIGINT open_ticks,h.up,h.dn,h.source_open
          FROM sessions s JOIN names n ON n.ipo_date<=s.d AND (n.out_date IS NULL OR s.d<n.out_date)
          LEFT JOIN raw.bars b ON n.security_id=b.security_id AND b.trade_date=s.d
          LEFT JOIN bounds h ON n.code=h.code AND h.d=s.d
        ), flagged AS (SELECT *,CASE
            WHEN NOT bar_present THEN 'missing_bar'
            WHEN tradestatus IS NULL OR tradestatus NOT IN(0,1) THEN 'unknown_status'
            WHEN is_suspended THEN 'suspended'
            WHEN open_ticks IS NULL OR open_ticks<=0 THEN 'missing_open'
            WHEN source_open IS NULL OR up IS NULL OR dn IS NULL THEN 'missing_external_bounds_or_open'
            WHEN open_ticks<>source_open THEN 'source_open_conflict'
            WHEN NOT (up>dn AND dn>0 AND open_ticks BETWEEN dn AND up) THEN 'out_of_range'
            ELSE 'known' END bound_status FROM base)
          SELECT * EXCLUDE(up,dn,source_open,open_ticks),
             CASE WHEN bound_status='known' THEN open_ticks=up END is_open_limit_up,
             CASE WHEN bound_status='known' THEN open_ticks=dn END is_open_limit_down
          FROM flagged""")
        # Anchor arbitrary price units at the start of each observed segment. The t-open
        # conversion uses only yesterday's close and today's ex-right reference.
        db.execute("""CREATE TABLE scales AS WITH prior AS (
            SELECT date,code,preclose, lag(close) OVER (PARTITION BY code ORDER BY date) prior_close
            FROM classified), steps AS (
            SELECT *, CASE WHEN prior_close>0 AND preclose>0 THEN ln(prior_close/preclose) END log_step
            FROM prior), segments AS (
            SELECT *, sum(CASE WHEN log_step IS NULL THEN 1 ELSE 0 END)
                OVER (PARTITION BY code ORDER BY date ROWS UNBOUNDED PRECEDING) price_segment
            FROM steps), scaled AS (
            SELECT *, exp(sum(coalesce(log_step,0)) OVER (PARTITION BY code,price_segment
                ORDER BY date ROWS UNBOUNDED PRECEDING)) scale_factor FROM segments)
            SELECT date,code,price_segment,scale_factor FROM scaled""")
        db.execute("""CREATE VIEW panel AS SELECT c.*,s.price_segment,
              CASE WHEN bar_present AND preclose>0 THEN scale_factor END open_adj_factor,
              CASE WHEN bar_present AND close>0 AND preclose>0 THEN close*scale_factor END adj_close
            FROM classified c JOIN scales s USING(date,code)""")
        staging = Path(scratch) / "panel.parquet"
        db.execute(
            f"COPY (SELECT * FROM panel ORDER BY date,code) TO '{staging.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        db.read_parquet(str(staging)).create_view("p")
        statsq = db.execute("""SELECT count(*) AS expected_stock_days,count(distinct code) AS codes,
            count(*) FILTER(WHERE bar_present) AS quoted_stock_days,
            count(*) FILTER(WHERE NOT bar_present) AS missing_bars,
            count(*) FILTER(WHERE is_suspended) AS suspended,
            count(*) FILTER(WHERE is_suspended=FALSE) AS reported_trading,
            count(*) FILTER(WHERE bound_status='known') AS open_bounds_comparable,
            count(distinct code) FILTER(WHERE out_date<=(SELECT max(d) FROM sessions)) AS delisted_in_scope,
            count(distinct code) FILTER(WHERE out_date<=(SELECT max(d) FROM sessions) AND is_suspended=FALSE) AS delisted_with_trading_bar
            FROM p""")
        stats = dict(zip([c[0] for c in statsq.description], statsq.fetchone()))
        stats.update(
            first_date=str(dates[0]),
            last_date=str(dates[1]),
            bulk_sha256=BULK_SHA,
            master_sha256=MASTER_SHA,
            parquet_sha256=digest(staging),
            bytes=staging.stat().st_size,
        )
        statusfile = Path(scratch) / "status.csv"
        db.execute(f"""COPY (SELECT year(date) AS calendar_year,bound_status,count(*) n FROM p GROUP BY ALL ORDER BY ALL)
            TO '{statusfile.as_posix()}' (HEADER, DELIMITER ',')""")
        db.close()
        os.replace(staging, DATA / "sh_sz_audit_panel.parquet")
        os.replace(statusfile, DATA / "coverage_by_year_status.csv")
    (DATA / "panel_facts.json").write_text(json.dumps(stats, indent=2) + "\n")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    perf = {
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "peak_process_mib": round(
            rss / (1024**2 if sys.platform == "darwin" else 1024), 2
        ),
        "duckdb": duckdb.__version__,
        "python": sys.version.split()[0],
    }
    (DATA / "build_performance.json").write_text(json.dumps(perf, indent=2) + "\n")
    print(json.dumps(stats))
    print(json.dumps(perf))


if __name__ == "__main__":
    main()
