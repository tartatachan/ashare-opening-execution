"""Restore the pinned, public SH/SZ daily-bar DuckDB; do not trust its embedded claims."""

import hashlib
import subprocess
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "source"
URL = "https://github.com/noblechang/a-share-data/releases/download/FREE_DATA_v0/ashare_pit.duckdb"
EXPECTED = "95601e2f1f5b62595a80e735a52da3a64c7446ebe7f8c984e3394b96f90e4778"
SIZE = 1001402368


def verify(path):
    if not path.is_file() or path.stat().st_size != SIZE:
        return False
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == EXPECTED


def main():
    SOURCE.mkdir(parents=True, exist_ok=True)
    dest = SOURCE / "ashare_pit.duckdb"
    if verify(dest):
        print(f"Verified {dest.name}: {EXPECTED}")
        return
    staging = dest.with_suffix(".duckdb.part")
    if not verify(staging):
        subprocess.run(
            [
                "curl",
                "-L",
                "--fail",
                "--retry",
                "3",
                "--continue-at",
                "-",
                URL,
                "-o",
                str(staging),
            ],
            check=True,
        )
    if not verify(staging):
        raise ValueError(
            "size or SHA-256 differs from pinned release; inspect partial file"
        )
    staging.replace(dest)
    print(f"Verified {dest.name}: {EXPECTED}")


if __name__ == "__main__":
    main()
