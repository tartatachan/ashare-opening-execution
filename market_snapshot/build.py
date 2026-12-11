"""Create a local execution view for SH/SZ; preserve the frozen audit panel."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
LIMITS = ROOT / "limit_evidence"
PANEL = DATA / "sh_sz_audit_panel.parquet"
BOUND_FILE = LIMITS / "private/open_bounds.parquet"
FINAL = DATA / "execution_panel.parquet"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require_empty(db, sql, reason):
    if row := db.execute(sql).fetchone():
        raise ValueError(f"{reason}: {row}")


def main():
    hashes = {
        str(p.relative_to(ROOT)): sha(p)
        for p in (PANEL, BOUND_FILE, LIMITS / "gap_quotes.csv", LIMITS / "aliases.csv")
    }
    baseline = json.loads((DATA / "panel_facts.json").read_text())
    if hashes[str(PANEL.relative_to(ROOT))] != baseline["parquet_sha256"]:
        raise ValueError("base snapshot differs from its frozen manifest")
    overlay_facts = json.loads((LIMITS / "coverage.json").read_text())
    if overlay_facts["original_panel_sha256"] != baseline["parquet_sha256"]:
        raise ValueError("limit evidence was built against a different panel")
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        stage = Path(tmp)
        db = duckdb.connect(str(stage / "work.db"))
        db.execute("SET threads=2")
        db.execute("SET memory_limit='2GB'")
        db.read_parquet(str(PANEL)).create_view("base")
        db.read_parquet(str(BOUND_FILE)).create_view("bounds")
        db.read_csv(str(LIMITS / "gap_quotes.csv"), header=True).create_view("nine")
        db.read_csv(str(LIMITS / "aliases.csv"), header=True).create_view("aliases")
        db.execute("""CREATE TABLE fixes AS SELECT n.*
              FROM nine n JOIN aliases a ON n.code=a.current_code AND n.code_at_event=a.historical_code
              WHERE n.moneytree_matched IS TRUE AND n.date<a.change_date AND n.volume>0 AND n.amount>0
                AND n.trading_evidence='positive_volume_and_turnover' AND n.preclose>0
                AND n.volume=trunc(n.volume) AND n.low>0 AND n.open BETWEEN n.low AND n.high
                AND n.close BETWEEN n.low AND n.high""")
        if db.sql("select count(*),count(distinct code) from fixes").fetchone() != (
            3,
            3,
        ):
            raise ValueError("expected exactly three cross-checked gap fills")
        require_empty(
            db,
            """SELECT date,code FROM fixes ANTI JOIN (SELECT date,code FROM base
               WHERE NOT bar_present) q USING(date,code) LIMIT 1""",
            "gap would overwrite an observed quote",
        )
        require_empty(
            db,
            """SELECT date,code FROM (SELECT date,code FROM base WHERE NOT bar_present) q
               ANTI JOIN fixes USING(date,code) LIMIT 1""",
            "unresolved historical gap",
        )
        require_empty(
            db,
            "SELECT date,code FROM bounds GROUP BY ALL HAVING count(*)<>1 LIMIT 1",
            "duplicate limits",
        )
        require_empty(
            db,
            """SELECT b.date,b.code FROM base b FULL OUTER JOIN bounds v USING(date,code)
              WHERE b.code IS NULL OR v.code IS NULL OR b.open IS DISTINCT FROM v.raw_open LIMIT 1""",
            "prices or key sets disagree",
        )
        require_empty(
            db,
            """SELECT date,code,status FROM bounds WHERE verified AND
              (low_limit IS NULL OR high_limit IS NULL OR low_limit<=0 OR high_limit<=low_limit OR
               round(raw_open*100) NOT BETWEEN round(low_limit*100) AND round(high_limit*100)) LIMIT 1""",
            "inconsistent supplied verified bound",
        )
        # Correct all price units from the start of each affected security's listing. A seam in the
        # middle of the series otherwise persists in every subsequent adjusted position and return.
        db.execute("""CREATE TABLE healed AS WITH bar AS (
            SELECT b.date,b.code,coalesce(n.close,b.close) AS close,coalesce(n.preclose,b.preclose) AS preclose
            FROM base b LEFT JOIN fixes n USING(date,code) WHERE b.code IN (SELECT code FROM fixes)
            ), prev AS (SELECT *,lag(close) OVER(PARTITION BY code ORDER BY date) AS prior_close FROM bar),
            steps AS (SELECT *,CASE WHEN prior_close>0 AND preclose>0 THEN ln(prior_close/preclose) END AS step FROM prev),
            segments AS (SELECT *,sum(CASE WHEN step IS NULL THEN 1 ELSE 0 END) OVER
               (PARTITION BY code ORDER BY date ROWS UNBOUNDED PRECEDING) AS price_segment FROM steps),
            scales AS (SELECT *,exp(sum(coalesce(step,0)) OVER(PARTITION BY code,price_segment
               ORDER BY date ROWS UNBOUNDED PRECEDING)) AS factor FROM segments)
            SELECT date,code,price_segment::double AS price_segment,
               CASE WHEN preclose>0 THEN factor END AS open_adj_factor,
               CASE WHEN preclose>0 AND close>0 THEN factor*close END AS adj_close FROM scales""")
        # Keep all ordinary rows from the base schema; independent limit evidence replaces only
        # execution fields. isST for a filled bar stays NULL unless an upstream status supports it.
        db.execute("""CREATE VIEW enriched AS SELECT b.* REPLACE(
             (b.bar_present OR n.code IS NOT NULL) AS bar_present,
             coalesce(n.open,b.open) AS open,coalesce(n.high,b.high) AS high,coalesce(n.low,b.low) AS low,
             coalesce(n.close,b.close) AS close,coalesce(n.preclose,b.preclose) AS preclose,
             coalesce(n.volume::bigint,b.volume) AS volume,coalesce(n.amount,b.amount) AS amount,
             CASE WHEN n.code IS NOT NULL THEN 1 ELSE b.tradestatus END AS tradestatus,
             CASE WHEN n.code IS NOT NULL THEN FALSE ELSE b.is_suspended END AS is_suspended,
             CASE WHEN n.code IS NOT NULL THEN n.close/n.preclose-1 ELSE b.vendor_day_return END AS vendor_day_return,
             CASE WHEN n.code IS NOT NULL THEN CASE WHEN n.hf_bounds_matched THEN n.high_limit END ELSE v.high_limit END AS high_limit,
             CASE WHEN n.code IS NOT NULL THEN CASE WHEN n.hf_bounds_matched THEN n.low_limit END ELSE v.low_limit END AS low_limit,
             (b.has_external_open OR n.code IS NOT NULL OR v.verified) AS has_external_open,
             CASE WHEN h.code IS NULL THEN b.price_segment ELSE h.price_segment END AS price_segment,
             CASE WHEN h.code IS NULL THEN b.open_adj_factor ELSE h.open_adj_factor END AS open_adj_factor,
             CASE WHEN h.code IS NULL THEN b.adj_close ELSE h.adj_close END AS adj_close),
             b.bound_status AS base_bound_status,
             CASE WHEN n.code IS NOT NULL AND n.hf_bounds_matched THEN 'rq_hf_gap_bounds'
                  WHEN n.code IS NOT NULL THEN 'gap_bounds_not_crosschecked'
                  ELSE v.status END AS limit_evidence_status,
             CASE WHEN n.code IS NOT NULL THEN 'rq_moneytree_alias_trade' ELSE 'baostock_bulk' END AS price_source,
             CASE WHEN n.code IS NOT NULL AND n.hf_bounds_matched THEN 'rq_hf'
                  WHEN n.code IS NOT NULL THEN NULL
                  WHEN v.status='rq_bounds_same_open' THEN 'rq'
                  WHEN v.status='hf_bounds_same_open' THEN 'hf'
                  WHEN v.status='two_bounds_same_open' THEN 'rq_hf' END AS limit_source,
             CASE WHEN b.date<a.change_date THEN a.historical_code ELSE b.code END AS execution_code
             FROM base b LEFT JOIN bounds v USING(date,code) LEFT JOIN fixes n USING(date,code)
             LEFT JOIN healed h USING(date,code) LEFT JOIN aliases a ON b.code=a.current_code""")
        db.execute("""CREATE VIEW output AS SELECT * REPLACE(
             CASE WHEN limit_source IS NOT NULL THEN 'known' ELSE limit_evidence_status END AS bound_status,
             CASE WHEN limit_source IS NOT NULL THEN round(open*100)=round(high_limit*100) END AS is_open_limit_up,
             CASE WHEN limit_source IS NOT NULL THEN round(open*100)=round(low_limit*100) END AS is_open_limit_down)
             FROM enriched""")
        dest = stage / "execution_panel.parquet"
        db.sql("select * from output order by date,code").write_parquet(
            str(dest), compression="zstd"
        )
        db.read_parquet(str(dest)).create_view("written")
        stats = db.sql("""SELECT count(*) AS listed_days,count(distinct code) AS securities,
              count(*) FILTER(WHERE NOT bar_present) AS missing_bars,
              count(*) FILTER(WHERE price_source='rq_moneytree_alias_trade') AS filled_bars,
              count(*) FILTER(WHERE tradestatus=1) AS trading_days,
              count(*) FILTER(WHERE bound_status='known') AS verified_open_bounds,
              count(*) FILTER(WHERE base_bound_status='known' AND bound_status!='known') AS quarantined_prior_known,
              count(*) FILTER(WHERE base_bound_status!='known' AND bound_status='known') AS added_known
              FROM written""")
        facts = dict(zip(stats.columns, stats.fetchone()))
        if (
            facts["listed_days"] != baseline["expected_stock_days"]
            or facts["filled_bars"] != 3
            or facts["missing_bars"]
        ):
            raise ValueError(f"unexpected delivered panel counts: {facts}")
        delta = """SELECT w.date,w.code,w.execution_code,b.open AS base_open,w.open AS final_open,w.high,w.low,
            w.close,w.preclose,w.volume,w.amount,w.tradestatus,w.isST,w.price_source,w.base_bound_status,
            w.bound_status,w.limit_source,w.high_limit,w.low_limit,b.price_segment AS old_segment,
            w.price_segment AS new_segment,b.open_adj_factor AS old_factor,w.open_adj_factor AS new_factor
            FROM written w JOIN base b USING(date,code) JOIN nine n USING(date,code) ORDER BY w.code,w.date"""
        db.sql(delta).write_csv(str(stage / "gap_trace.csv"), header=True)
        db.sql("""SELECT limit_evidence_status,limit_source,count(*) AS listed_days
             FROM written GROUP BY ALL ORDER BY ALL""").write_csv(
            str(stage / "limit_counts.csv"), header=True
        )
        os.replace(dest, FINAL)
        for name in ("gap_trace.csv", "limit_counts.csv"):
            os.replace(stage / name, HERE / name)
        facts.update(
            inputs=hashes, output_sha256=sha(FINAL), bytes=FINAL.stat().st_size
        )
        (stage / "metrics.json").write_text(json.dumps(facts, indent=2) + "\n")
        os.replace(stage / "metrics.json", HERE / "metrics.json")
        print(json.dumps(facts))


if __name__ == "__main__":
    main()
