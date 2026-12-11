"""Plot the paired opening-limit effect for the monthly illiquidity baskets."""

import argparse
import csv
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
MONTHS = ROOT / "counterfactual/results/development_months.csv"


def plot(months, output):
    with months.open(encoding="utf-8", newline="") as source:
        rows = sorted(
            (row for row in csv.DictReader(source) if row["signal"] == "amihud"),
            key=lambda row: row["origin"],
        )
    valued, missing = [], []
    for row in rows:
        day = date.fromisoformat(row["origin"])
        if row["relaxed_minus_strict"] == "":
            missing.append(day)
        else:
            valued.append((day, 10_000 * float(row["relaxed_minus_strict"])))

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 2.95), layout="constrained")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b4bcc1")
    ax.tick_params(length=0, pad=6, labelcolor="#344450")
    ax.grid(axis="y", color="#e5e9eb")
    ax.set_axisbelow(True)
    ax.axhline(0, color="#697880", linewidth=0.9)
    for day in missing:
        x = mdates.date2num(day)
        ax.axvspan(x - 9, x + 9, color="#ece8dd", zorder=0)
    dates, changes = zip(*valued)
    ax.vlines(dates, 0, changes, color="#25786e", linewidth=2)
    ax.scatter(dates, changes, color=["#25786e" if value else "#77848b" for value in changes],
               s=19, zorder=3)
    peak_day, peak_bp = max(valued, key=lambda observation: observation[1])
    ax.annotate(f"{peak_day:%b %Y}   {peak_bp:+.1f} bp", (peak_day, peak_bp),
                xytext=(-8, -3), textcoords="offset points", ha="right", va="center",
                color="#155e55", fontsize=10)
    ax.set_title("Effect of relaxing the opening-limit rule", loc="left", weight="bold",
                 color="#20333e", fontsize=14, pad=14)
    ax.set_ylabel("Change in ending wealth (bp)")
    ax.set_xlabel("Monthly basket formation date  ·  shaded dates have an unpriced difference")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(3, 9)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylim(-15, peak_bp * 1.12)
    ax.set_yticks([0, 40, 80, 120])
    metadata = {".png": {"Software": "Matplotlib"}, ".svg": {"Date": None},
                ".pdf": {"CreationDate": None, "ModDate": None}}
    fig.savefig(output, dpi=300, metadata=metadata[output.suffix.lower()])
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", type=Path, default=MONTHS)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/monthly-opening-limit.png")
    args = parser.parse_args()
    plot(args.months, args.output)
