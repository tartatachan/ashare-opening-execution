"""Restore, verify and cross-check the RQAlpha monthly day-bar archive locally."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import duckdb
import h5py
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
PRIVATE = BASE / "private"
PANEL = BASE.parent / "data/sh_sz_audit_panel.parquet"
URL = "https://bundle.assets.ricequant.com/bundles_v4/rqbundle_202612.tar.bz2"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(manifest, fetch):
    archive = PRIVATE / "rqbundle_202612.tar.bz2"
    if not archive.exists() and fetch:
        stage = archive.with_suffix(".bz2.part")
        subprocess.run(
            [
                "curl",
                "-fLsS",
                "--retry",
                "2",
                "--connect-timeout",
                "12",
                URL,
                "-o",
                str(stage),
            ],
            check=True,
        )
        if digest(stage) != manifest["archive_sha256"]:
            raise ValueError("upstream bytes differ from the pinned local release")
        stage.replace(archive)
    if not archive.is_file() or digest(archive) != manifest["archive_sha256"]:
        raise ValueError(
            "pinned archive missing or changed; pass --fetch to restore a missing copy"
        )
    target = PRIVATE / "stocks.h5"
    if target.exists() and digest(target) == manifest["h5_sha256"]:
        return target
    with tarfile.open(archive, mode="r|bz2") as tar:
        for m in tar:
            if m.name == "stocks.h5" and m.isfile() and m.size == manifest["h5_bytes"]:
                stage = target.with_suffix(".h5.part")
                with tar.extractfile(m) as source, stage.open("wb") as out:
                    shutil.copyfileobj(source, out, 1024**2)
                if digest(stage) != manifest["h5_sha256"]:
                    raise ValueError("stock-bar HDF5 hash mismatch")
                stage.replace(target)
                return target
    raise ValueError("pinned archive missing stocks.h5")


def normalize(hdf, db):
    db.execute(
        """CREATE TABLE rq(date DATE,code VARCHAR,rq_open DOUBLE,rq_ref DOUBLE,rq_up DOUBLE,rq_down DOUBLE)"""
    )
    chunks = []

    def flush():
        frame = pd.concat(chunks, ignore_index=True)
        db.register("h5_rows", frame)
        db.execute(
            """INSERT INTO rq SELECT strptime(date::VARCHAR,'%Y%m%d')::DATE,code,rq_open,rq_ref,rq_up,rq_down FROM h5_rows"""
        )
        db.unregister("h5_rows")
        chunks.clear()

    inventory = {}
    with h5py.File(hdf, "r") as f:
        for symbol, data in f.items():
            ident, _, venue = symbol.partition(".")
            inventory[venue] = inventory.get(venue, 0) + 1
            suffix = {"XSHG": "SH", "XSHE": "SZ"}.get(venue)
            if not suffix or len(ident) != 6 or not ident.isdigit():
                continue
            bar = data[:]
            dates = bar["datetime"]
            if len(dates) == 0:
                continue
            if dates.max() > 99991231:
                dates = dates // 1000000
            if dates.min() < 19000101 or dates.max() > 21001231:
                raise ValueError(f"unknown date encoding for {symbol}")
            keep = dates >= 20100101
            if not np.any(keep):
                continue
            bar = bar[keep]
            chunks.append(
                pd.DataFrame(
                    {
                        "date": dates[keep],
                        "code": ident + "." + suffix,
                        "rq_open": bar["open"],
                        "rq_ref": bar["prev_close"],
                        "rq_up": bar["limit_up"],
                        "rq_down": bar["limit_down"],
                    }
                ).replace([np.inf, -np.inf], np.nan)
            )
            if len(chunks) >= 64:
                flush()
        if chunks:
            flush()
    if db.sql(
        "select code,date from rq group by all having count(*)!=1 limit 1"
    ).fetchone():
        raise ValueError("repeated RQ symbol/date")
    return inventory


def records(result):
    return [dict(zip(result.columns, r)) for r in result.fetchall()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download missing pinned official monthly release",
    )
    args = parser.parse_args()
    PRIVATE.mkdir(exist_ok=True)
    manifest = json.loads((BASE / "manifest.json").read_text())
    panel_digest = digest(PANEL)
    expected = json.loads((PANEL.parent / "panel_facts.json").read_text())[
        "parquet_sha256"
    ]
    if expected != panel_digest:
        raise ValueError("base panel hash mismatch")
    hdf = restore(manifest, args.fetch)
    with tempfile.TemporaryDirectory(dir=PRIVATE) as tmp:
        db = duckdb.connect(str(Path(tmp) / "stage.duckdb"))
        db.execute("SET threads=3")
        db.execute("SET memory_limit='2GB'")
        inventory = normalize(hdf, db)
        db.read_parquet(str(PANEL)).create_view("panel")
        db.execute("CREATE TABLE compared AS " + (BASE / "classify.sql").read_text())
        if db.sql(
            "SELECT (SELECT count(*) FROM compared)!=(SELECT count(*) FROM panel)"
        ).fetchone()[0]:
            raise ValueError("unexpected row amplification in quote join")
        cutoff = db.sql("select max(date) from compared").fetchone()[0]
        db.execute("""CREATE VIEW eval AS SELECT *,CASE WHEN out_date<=(SELECT max(date) FROM panel) THEN 'delisted' ELSE 'no_exit_by_end' END cohort,
            year(date) AS calendar_year,(original_status='known') AS prior,
            status NOT IN ('suspended','missing_status','unknown_status') AS active
            FROM compared""")
        fields = """count(*) AS active_stock_days,count(*) FILTER(WHERE prior) AS prior_verified,
            count(*) FILTER(WHERE verified) AS verified,
            count(*) FILTER(WHERE verified AND NOT prior) AS newly_supported,
            count(*) FILTER(WHERE NOT verified AND prior) AS prior_quarantined,
            count(*) FILTER(WHERE status='two_bounds_same_open') AS both_agree,
            count(*) FILTER(WHERE status IN ('bounds_disagreement','source_disagreement','hf_nonstandard_disagreement')) AS quarantined_disagreement"""
        overall = records(db.sql(f"SELECT {fields} FROM eval WHERE active"))[0]
        cohorts = records(
            db.sql(
                f"SELECT cohort, {fields} FROM eval WHERE active GROUP BY ALL ORDER BY ALL"
            )
        )
        years = db.sql(
            f"SELECT calendar_year,cohort,{fields} FROM eval WHERE active GROUP BY ALL ORDER BY ALL"
        )
        years.write_csv(str(BASE / "coverage_by_year.csv"), header=True)
        db.sql(
            "SELECT status,rq_status,count(*) stock_days FROM compared GROUP BY ALL ORDER BY ALL"
        ).write_csv(str(BASE / "reason_counts.csv"), header=True)
        db.sql("""SELECT date,code,status,rq_status,raw_open,rq_open,rq_ref,rq_up,rq_down,hf_up,hf_down
               FROM compared WHERE status IN ('bounds_disagreement','source_disagreement','hf_nonstandard_disagreement','rq_outside_band','rq_nonstandard_band')
               QUALIFY row_number() OVER(PARTITION BY status ORDER BY date,code)<=12 ORDER BY status,date,code
               """).write_csv(str(BASE / "conflict_examples.csv"), header=True)
        out = Path(tmp) / "open_bounds.parquet"
        db.execute(f"""COPY (SELECT date,code,raw_open,high_limit,low_limit,verified,status
            FROM compared ORDER BY date, code) TO '{out}' (FORMAT parquet,COMPRESSION zstd)""")
        db.close()
        out.replace(PRIVATE / "open_bounds.parquet")
    stats = dict(
        scope="SH/SZ listed-day panel",
        last_panel_date=str(cutoff),
        source_keys_by_venue=inventory,
        original_panel_sha256=panel_digest,
        source_archive_sha256=manifest["archive_sha256"],
        total=overall,
        by_cohort=cohorts,
    )
    (BASE / "coverage.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
