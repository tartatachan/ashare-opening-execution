"""Generate the public fixture without vendor inputs. All prices use integer cents internally."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "synthetic_50x252.csv.gz"
MANIFEST = HERE / "sample_manifest.json"
SEED = 17031
COLUMNS = (
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "open_adj_factor",
    "adj_close",
    "is_suspended",
    "is_open_limit_up",
    "is_open_limit_down",
)


def synthetic_dates():
    first = date(2000, 1, 1)
    weekdays = [
        first + timedelta(days=i)
        for i in range(366)
        if (first + timedelta(days=i)).weekday() < 5
    ]
    return [weekdays[i * (len(weekdays) - 1) // 251] for i in range(252)]


def price_in_cents(previous, change_bps):
    return max(1, (previous * (10000 + change_bps) + 5000) // 10000)


def display_price(cents):
    return f"{cents // 100}.{cents % 100:02d}"


def synthetic_csv():
    rng = random.Random(SEED)
    previous = [rng.randint(800, 6500) for _ in range(50)]
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    for day in synthetic_dates():
        shock = rng.randint(-80, 80)
        for i, prior in enumerate(previous):
            event = rng.randrange(1000)
            suspended, up, down = event < 15, 15 <= event < 35, 35 <= event < 55
            opening_move = (
                1000 if up else -1000 if down else shock + rng.randint(-150, 150)
            )
            opening = prior if suspended else price_in_cents(prior, opening_move)
            if suspended:
                high = low = close = prior
                volume = 0
            else:
                upper, lower = price_in_cents(prior, 1000), price_in_cents(prior, -1000)
                close = min(
                    upper, max(lower, price_in_cents(opening, rng.randint(-220, 220)))
                )
                high = min(
                    upper, price_in_cents(max(opening, close), rng.randrange(60))
                )
                low = max(
                    lower, price_in_cents(min(opening, close), -rng.randrange(60))
                )
                volume = rng.randint(2000, 50000) * 100
            amount = ((opening + close) * volume) // 200
            prices = map(display_price, (opening, high, low, close))
            writer.writerow(
                [
                    day.isoformat(),
                    f"SIM{i + 1:03d}",
                    *prices,
                    volume,
                    amount,
                    1,
                    display_price(close),
                    int(suspended),
                    int(up),
                    int(down),
                ]
            )
            previous[i] = close
    return stream.getvalue().encode("ascii")


def generate(output):
    raw = synthetic_csv()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / SAMPLE.name).open("wb") as destination:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=destination, mtime=0
        ) as compressed:
            compressed.write(raw)
    dates = synthetic_dates()
    manifest = {
        "dataset": "synthetic_50x252",
        "synthetic": True,
        "seed": SEED,
        "file": SAMPLE.name,
        "sha256_uncompressed": hashlib.sha256(raw).hexdigest(),
        "securities": 50,
        "sessions": len(dates),
        "rows": len(dates) * 50,
        "first_date": dates[0].isoformat(),
        "last_date": dates[-1].isoformat(),
    }
    (output / MANIFEST.name).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args().output)
