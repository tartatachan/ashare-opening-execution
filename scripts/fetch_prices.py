"""Fetch immutable Parquet objects and validate the source LFS digests."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "snapshot"
REV = "02f0387a96fc161d5eb8ccb5b0b9a262402d0310"
DATASET = "ellendan/a-share-prices"
MASTER_SHA = "ac2a8d7807caeb750eb28abb52a88536436d92fca85da72300ea7795ef005e8f"


def digest(path):
    with path.open("rb") as raw:
        return hashlib.file_digest(raw, "sha256").hexdigest()


def verify(path, item):
    return (
        path.is_file()
        and path.stat().st_size == item["size"]
        and digest(path) == item["lfs"]["oid"]
    )


def shard_metadata():
    legacy = SNAP / "hf-parquet.json"
    if legacy.is_file():
        return json.loads(legacy.read_text())
    assets = json.loads((ROOT / "provenance/assets.json").read_text())["assets"]
    prefix = f"https://huggingface.co/datasets/{DATASET}/resolve/{REV}/"
    return [
        {
            "path": a["url"][len(prefix) :],
            "size": a["bytes"],
            "lfs": {"oid": a["sha256"]},
        }
        for a in assets
        if a.get("url", "").startswith(prefix)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--origin",
        choices=["https://huggingface.co", "https://hf-mirror.com"],
        default="https://huggingface.co",
    )
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if digest(SNAP / "security_master.csv") != MASTER_SHA:
        raise ValueError("BaoStock security master differs from the handoff snapshot")
    for item in shard_metadata():
        dest = SNAP / Path(item["path"]).name
        if verify(dest, item):
            continue
        staging = dest.with_suffix(".parquet.part")
        if not verify(staging, item):
            if args.offline:
                raise SystemExit(f"missing or corrupt original: {dest.name}")
            url = f"{args.origin}/datasets/{DATASET}/resolve/{REV}/{item['path']}?download=true"
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "2",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "600",
                    url,
                    "-o",
                    str(staging),
                ],
                check=True,
            )
            if not verify(staging, item):
                raise ValueError(f"digest mismatch: {staging.name}")
        staging.replace(dest)
    print("All source objects and the security master match their pinned SHA-256.")


if __name__ == "__main__":
    main()
