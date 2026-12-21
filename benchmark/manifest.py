#!/usr/bin/env python3
"""Record the native benchmark executable, selected tools and exact input files."""

import argparse
import hashlib
import json
import os
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(mode):
    paths = ["benchmark/manifest.py", "benchmark/compare.py", "benchmark/run.sh"]
    if mode == "candle":
        paths += [
            "benchmark/candle/" + name
            for name in ("Cargo.toml", "Cargo.lock", "src/main.rs", "build.sh")
        ]
    else:
        paths += [
            "benchmark/src/main.rt",
            "benchmark/build.sh",
            "scripts/build-crate.sh",
            "scripts/check-rattle.sh",
            "RATTLE_REVISION",
            "RATTLE_COMPILER.sha256",
        ]
        for folder in ("rattle/linalg/src", "rattle/checkpoint/src", "rattle/kernel/src", "rattle/nn/src"):
            paths.extend(
                str(path.relative_to(ROOT)) for path in sorted((ROOT / folder).rglob("*.rt"))
            )
    return {path: digest(ROOT / path) for path in paths}


def read_manifest(binary, mode):
    data = json.loads(Path(str(binary) + ".build.json").read_text())
    if data["mode"] != mode or data["binary_sha256"] != digest(binary):
        raise ValueError(f"{binary} mode or executable digest mismatch")
    if data["source_sha256"] != sources(mode):
        raise ValueError(f"Source changed since {binary} was built. Rebuild before comparing.")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "optimized", "candle"])
    parser.add_argument("binary", type=Path)
    parser.add_argument("--rattle", type=Path)
    args = parser.parse_args()
    record = {
        "mode": args.mode,
        "binary_sha256": digest(args.binary),
        "source_sha256": sources(args.mode),
    }
    if args.mode == "candle":
        lock = tomllib.loads((ROOT / "benchmark/candle/Cargo.lock").read_text())
        record.update(
            version=next(p["version"] for p in lock["package"] if p["name"] == "candle-core"),
            rustc=subprocess.check_output(["rustc", "--version"], text=True).strip(),
            cargo=subprocess.check_output(["cargo", "--version"], text=True).strip(),
            rustflags=os.environ.get("RUSTFLAGS", ""),
            profile="release",
            rustc_host=subprocess.check_output(["rustc", "-vV"], text=True).strip(),
        )
    elif args.rattle:
        record.update(
            unproved=True,
            strict=os.environ.get("BOROS_STRICT_TOOLCHAIN") == "1",
            compiler_sha256=digest(args.rattle / "rattle/build/rattle"),
            rattle_revision=subprocess.check_output(
                ["git", "-C", args.rattle, "rev-parse", "HEAD"], text=True
            ).strip(),
        )
    else:
        parser.error("A Boros build requires --rattle")
    Path(str(args.binary) + ".build.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
