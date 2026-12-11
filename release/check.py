"""Check the distributable file list and rebuild published monthly statistics offline."""

from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from signal_development.monthly_alignment import summarize
from counterfactual.development import monthly_interval


def release_inventory(root):
    names = (root / "release/files.txt").read_text(encoding="utf-8").splitlines()
    if sorted(set(names)) != names:
        raise ValueError("Inventory must be unique and sorted")
    if (root / ".git").exists():
        tracked = set(
            subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
            .decode()
            .split("\0")
        ) - {""}
        if tracked != set(names):
            raise ValueError(
                f"Git and release inventory differ: {sorted(tracked ^ set(names))}"
            )
    for name in names:
        path = root / name
        parts = PurePosixPath(name).parts
        if (
            not path.is_file()
            or path.is_symlink()
            or not path.resolve().is_relative_to(root)
        ):
            raise ValueError(f"Missing or external release member: {name}")
        forbidden = {
            "private",
            "snapshot",
            "sources",
            "node_modules",
            "__pycache__",
            ".git",
            "raw",
        }
        if any(part in forbidden or part.startswith(".venv") for part in parts):
            raise ValueError(f"Local-only directory in inventory: {name}")
        if path.stat().st_size > 4_000_000 or path.suffix in {
            ".duckdb",
            ".h5",
            ".parquet",
            ".db",
            ".zip",
        }:
            raise ValueError(f"Unexpected data object in release: {name}")
        if path.suffix in {".py", ".md", ".csv", ".json", ".txt", ".yml"}:
            text = path.read_text(encoding="utf-8-sig")
            if any(s in text for s in ("/" + "Users/", "BEGIN " + "PRIVATE KEY-----")):
                raise ValueError(f"Local path or private key in release: {name}")
    return len(names)


def monthly_evidence():
    folder = ROOT / "signal_development/monthly_results"
    months = pd.read_csv(
        folder / "months.csv", parse_dates=["decision", "entry", "exit"]
    )
    assert months.decision.is_unique and (months.decision < months.entry).all()
    assert (months.entry < months.exit).all() and months.exit.max() < pd.Timestamp(
        "2013-01-01"
    )
    assert (months.exit.iloc[:-1].to_numpy() == months.entry.iloc[1:].to_numpy()).all()
    assert (months.origin_names >= months.labeled_names).all()
    assert (
        months.labeled_names
        == months.pass_names + months.blocked_labeled + months.unknown_entry_labeled
    ).all()
    rebuilt = summarize(months).set_index(["signal", "sample"])
    saved = pd.read_csv(folder / "metrics.csv").set_index(["signal", "sample"])
    pd.testing.assert_frame_equal(
        rebuilt, saved, check_exact=False, rtol=2e-6, atol=1e-9
    )
    ml = pd.read_csv(ROOT / "execution_ml/results/metrics.csv").set_index("model")
    assert ml.n.nunique() == ml.events.nunique() == 1
    np.testing.assert_allclose(ml.event_rate, ml.events / ml.n)
    for key in ["logistic", "prior_open_and_close_flags", "previous_close_flag"]:
        assert 0 < ml.loc[key, "average_precision"] <= 1
    print(
        f"{len(months)} complete development holding periods; {int(months.labeled_names.sum()):,} monthly return labels."
    )


def check_counterfactual():
    folder = ROOT / "counterfactual/results"
    monthly = pd.read_csv(folder / "development_months.csv")
    summary = pd.read_csv(folder / "development_summary.csv").set_index("signal")
    for signal, group in monthly.groupby("signal"):
        reference = summary.loc[signal]
        effect = group.relaxed_minus_strict
        assert reference.months == len(group) == 34
        assert reference.identified_differences == effect.notna().sum()
        assert (
            reference.priced_both_levels
            == (group.strict_return.notna() & group.relaxed_return.notna()).sum()
        )
        np.testing.assert_allclose(
            reference.mean_identified_relaxed_minus_strict_bp,
            effect.mean() * 10000,
            rtol=1e-8,
        )
        for column, expected in monthly_interval(group.origin, effect).items():
            np.testing.assert_allclose(
                reference[column], expected, rtol=1e-7, atol=1e-8
            )
        expected = {
            "positive_identified": effect.gt(0).sum(),
            "negative_identified": effect.lt(0).sum(),
            "median_identified_bp": effect.median() * 10000,
            "max_identified_bp": effect.max() * 10000,
            "min_identified_bp": effect.min() * 10000,
            "fee_observed_months": group.strict_floor_extra_yuan.count(),
            "mean_floor_extra_yuan": group.strict_floor_extra_yuan.mean(),
            "floor_unfunded_months": group.strict_floor_unfunded.sum(),
        }
        for key, value in expected.items():
            np.testing.assert_allclose(reference[key], value, rtol=1e-7, atol=1e-8)
    print(
        f"{len(monthly)} monthly basket contrasts across {len(summary)} fixed signals verified."
    )


def check_accounts():
    folder = ROOT / "signal_development/liquid_account"
    daily = pd.read_csv(folder / "portfolio_daily.csv")
    records = pd.read_csv(folder / "portfolio.csv").set_index(["strategy", "scenario"])
    for pair, series in daily.groupby(["strategy", "scenario"]):
        assert series.date.is_monotonic_increasing and series.date.is_unique
        summary = records.loc[pair]
        np.testing.assert_allclose(
            series.nav.iloc[-1] - 1, summary.net_return, rtol=1e-8
        )
        np.testing.assert_allclose(
            (series.nav / series.nav.cummax() - 1).min(),
            summary.max_drawdown,
            rtol=1e-8,
        )
        np.testing.assert_allclose(
            series.cost.sum(), summary.total_cost_yuan, atol=1e-6
        )
    print(
        f"{len(records)} strategy and cost scenarios reconciled to daily NAV and costs."
    )


def check_classification():
    folder = ROOT / "execution_ml/results"
    metrics = pd.read_csv(folder / "metrics.csv").set_index("model")
    calibration = pd.read_csv(folder / "calibration.csv")
    coverage = pd.read_csv(folder / "coverage.csv").set_index("origin_year")
    for row in coverage.itertuples():
        assert (
            row.origin_eligible == row.scored + row.next_suspended + row.unknown_label
        )
    for model, bins in calibration.groupby("model"):
        counts = bins.n.to_numpy()
        row = metrics.loc[model]
        assert counts.sum() == row.n == coverage.loc[2012, "scored"]
        np.testing.assert_allclose(counts @ bins.observed_rate, row.events, atol=1e-6)
    print(
        f"{len(metrics)} opening-risk models reconciled to 2012 eligibility and calibration bins."
    )


def check_reader_entry():
    import re
    from urllib.parse import unquote, urlsplit

    for source in ROOT.rglob("*.md"):
        if source.is_relative_to(ROOT / "build") or any(
            part.startswith(".") for part in source.relative_to(ROOT).parts
        ):
            continue
        for href in re.findall(r"\]\(([^)]+)\)", source.read_text()):
            link = urlsplit(href.strip("<>"))
            if link.scheme or not link.path:
                continue
            dest = (source.parent / unquote(link.path)).resolve()
            if not dest.is_relative_to(ROOT) or not dest.exists():
                raise ValueError(
                    f"Unshipped reference in {source.relative_to(ROOT)}: {href}"
                )


if __name__ == "__main__":
    print(f"{release_inventory(ROOT)} inventory entries verified.")
    monthly_evidence()
    check_counterfactual()
    check_accounts()
    check_classification()
    check_reader_entry()
