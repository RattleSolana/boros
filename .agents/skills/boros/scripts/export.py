#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export a previously checked starter project without collecting other workspace files."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

FILES = ("recipe.json", "transform.json", "train.py", "model.bnet", "boros.pyz")


def checked(folder, name, expected):
    path = folder/name
    limit = (201 << 20) if name == "model.bnet" else (512 << 10)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"expected a regular Boros file for {name}")
    with path.open("rb") as stream:
        data = stream.read(limit+1)
    if len(data) > limit or sha256(data).hexdigest() != expected:
        raise ValueError(f"{name} differs from the trusted report")
    return data


def export(folder, expect, out):
    raw = checked(folder, "report.json", expect)
    report = json.loads(raw)
    if not isinstance(report, dict) or report.get("format") != "BOROS-PROJECT-1":
        raise ValueError("expected a Boros starter project")
    hashes = report.get("files")
    if not isinstance(hashes, dict) or set(hashes) != set(FILES):
        raise ValueError("unexpected starter file list")

    def add(archive, name, data):
        entry = ZipInfo("my-network/" + name)
        entry.create_system = 3
        entry.external_attr = 0o100600 << 16
        archive.writestr(entry, data)

    # Write exactly the bytes that passed the checks, in a new private file.
    with TemporaryDirectory(dir=out.parent) as staging:
        path = Path(staging)/"project.zip"
        with ZipFile(path, "x") as archive:
            add(archive, ".gitignore", b"*\n")
            add(archive, "report.json", raw)
            for name in FILES:
                add(archive, name, checked(folder, name, hashes[name]))
        path.chmod(0o600)
        os.link(path, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--expect", required=True, help="report SHA-256 saved at training time")
    parser.add_argument("--out", type=Path, required=True, help="new private ZIP file")
    args = parser.parse_args()
    try:
        export(args.project, args.expect, args.out)
        print(f"Saved {args.out} with the project under my-network/")
    except (ValueError, RecursionError, OSError) as exc:
        parser.error(str(exc))
