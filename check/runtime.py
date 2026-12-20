#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise a relocated offline package from outside the Boros checkout."""

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def run(command, cwd, *, reject=None):
    env = os.environ.copy()
    env.pop("BOROS_BIN_DIR", None)
    result = subprocess.run(command, cwd=cwd, env=env, text=True,
                            capture_output=True, timeout=90)
    if reject is not None:
        if result.returncode != 2 or reject not in result.stderr:
            raise AssertionError((command, result.stderr))
    elif result.returncode:
        raise AssertionError((command, result.stderr))
    return result.stdout.strip()


def test(tmp, directory):
    package = [sys.executable, "-I", "-B", ROOT / "scripts/package-runtime.py"]
    if directory:
        package += ["--verified", directory.resolve()]
    run([*package, "--check"], tmp)
    first = tmp / "kit"
    run([*package, first], tmp)
    run([*package, first], tmp, reject="File exists")
    copy = tmp / "portable runtime"
    first.rename(copy)
    manifest = (copy / "SHA256SUMS").read_bytes()
    run(["sha256sum", "-c", "SHA256SUMS"], copy)
    run([*package, first], tmp)
    if manifest != (first / "SHA256SUMS").read_bytes():
        raise AssertionError("bundle depends on its location")
    if any(p.is_symlink() or p.name.endswith(".key") for p in first.rglob("*")):
        raise AssertionError("unexpected file in runtime")
    if any(str(d).encode() in manifest for d in (ROOT, tmp)):
        raise AssertionError("manifest contains absolute paths")
    trainer = first / "bin/boros"
    receiver = copy / "bin/boros"
    # A public entry point must resolve its own package and keep the caller's cwd.
    link = tmp / "try-boros"
    link.symlink_to(receiver)
    run([link, "doctor"], tmp)
    shutil.copyfile(copy / "examples/csv/train.csv", tmp / "data.csv")
    shutil.copyfile(copy / "examples/csv/predict.csv", tmp / "x.csv")
    options = ["--outputs", "1", "--seed", "0", "--lr", ".25"]
    auth, sign = [], []
    if importlib.util.find_spec("cryptography"):
        run([first / "bin/boros-run", "keygen", "signer"], tmp)
        # Both pinned Linear executables must resolve inside the relocated kit.
        run([copy / "bin/boros-run", "demo", "--out", "signed-demo"], tmp)
        shutil.copyfile(tmp / "signer/public.hex", tmp / "trusted.hex")
        auth = ["--owner", "trusted.hex"]
        sign = ["--sign-with", "signer"]
    head = run([trainer, "train", "data.csv", *options, "--epochs", "4",
                "--out", "first.bnet", *sign], tmp)
    if head != hashlib.sha256((tmp / "first.bnet").read_bytes()).hexdigest():
        raise AssertionError("wrong checkpoint head")
    run([link, "verify", "first.bnet", "data.csv", "--expect", head, *auth], tmp)
    run([link, "diagnose", "first.bnet", "data.csv", "--expect", head, *auth], tmp)
    result = run([receiver, "predict", "first.bnet", "x.csv", "--expect", head, *auth], tmp)
    if result.splitlines() != ["2.8125", "-0.9375"]:
        raise AssertionError("wrong prediction after relocation")
    next_head = run([receiver, "resume", "first.bnet", "data.csv", "--out", "next.bnet",
                     "--expect", head, *auth, *sign], tmp)
    full = run([trainer, "train", "data.csv", *options, "--epochs", "5",
                "--out", "continuous.bnet", *sign], tmp)
    if next_head != full:
        raise AssertionError("checkpoint changed after relocation")
    run([link, "verify", "next.bnet", "data.csv", "--expect", head, *auth],
        tmp, reject="pinned head")
    run(["sha256sum", "-c", "SHA256SUMS"], copy)
    run(["sha256sum", "-c", "SHA256SUMS"], first)
    (copy / "runtime/train_net").write_bytes(b"changed")
    run([link, "doctor"], tmp, reject="pinned verdict")
    run([*package[:4], "--verified", copy / "runtime", tmp / "unused"], tmp, reject="pinned")
    if (tmp / "unused").exists():
        raise AssertionError("published corrupt runtime")
    print("Relocated runtimes reproduced the same checkpoint and rejected a changed executable")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verified", type=Path)
    args = cli.parse_args()
    with TemporaryDirectory(prefix="boros-package-") as work:
        test(Path(work), args.verified)


if __name__ == "__main__":
    main()
