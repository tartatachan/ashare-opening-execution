"""Inspect or verify pinned research inputs. Downloads are explicit and one object at a time."""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("assets.json")


def read_manifest():
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if records["format_version"] != 1:
        raise ValueError("unsupported manifest version")
    result = {}
    paths = set()
    for item in records["assets"]:
        name = item["id"]
        path = Path(item["path"])
        if (
            name in result
            or str(path) in paths
            or path.is_absolute()
            or ".." in path.parts
            or not path.parts
            or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
            or item["bytes"] < 1
        ):
            raise ValueError(f"invalid manifest entry {name}")
        if "url" in item and urlsplit(item["url"]).scheme != "https":
            raise ValueError(f"expected HTTPS for {name}")
        paths.add(str(path))
        result[name] = item
    return result


def private_path(root, item):
    dest = root / item["path"]
    if not dest.resolve().is_relative_to(root.resolve()) or dest.is_symlink():
        raise ValueError(
            f"path outside the chosen private layout or symbolic link: {dest}"
        )
    return dest


def verify(path, item):
    if not path.is_file():
        raise ValueError(f"missing {path}")
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"size mismatch for {path}")
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(root, item):
    dest = private_path(root, item)
    if dest.exists():
        verify(dest, item)
        return
    if "url" not in item:
        raise ValueError(f"manual restore required: {item['restore']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stage:
        tmp = Path(stage.name)
    try:
        saved = 0
        with urlopen(item["url"], timeout=60) as response, tmp.open("wb") as output:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                saved += len(block)
                if saved > item["bytes"]:
                    raise ValueError(
                        f"provider object exceeds pinned size for {dest.name}"
                    )
                output.write(block)
        verify(tmp, item)
        try:
            os.link(tmp, dest)
        except FileExistsError:
            verify(dest, item)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="read metadata, without data files or network")
    v = commands.add_parser(
        "verify", help="verify local files; defaults to all manifest entries"
    )
    v.add_argument("ids", nargs="*", metavar="ID")
    f = commands.add_parser("fetch", help="restore one object from its pinned URL")
    f.add_argument("id", metavar="ID")
    for sub in (f, v):
        sub.add_argument(
            "--root",
            required=True,
            type=Path,
            help="private directory containing the manifest paths",
        )
    args = parser.parse_args()
    entries = read_manifest()
    if args.command == "list":
        for name, item in entries.items():
            mode = "fetch" if "url" in item else "manual"
            print(f"{name}\t{mode}\t{item['bytes']}\t{item['path']}")
        return
    ids = [args.id] if args.command == "fetch" else (args.ids or list(entries))
    unknown = set(ids).difference(entries)
    if unknown:
        parser.error("unknown asset(s): " + ", ".join(sorted(unknown)))
    for name in ids:
        item = entries[name]
        if args.command == "fetch":
            fetch(args.root, item)
        else:
            verify(private_path(args.root, item), item)
        print(f"verified {name}")
    print(f"{len(ids)} object(s) matched the manifest")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
