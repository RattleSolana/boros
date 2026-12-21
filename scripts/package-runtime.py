#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate just the pinned executables and copy the self-contained host tools."""

import argparse
from hashlib import sha256
from pathlib import Path
import runpy
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
TARGETS = runpy.run_path(str(ROOT / "boros_run/_programs.py"))["TARGETS"]
FILES = (
    "LICENSE", "NOTICE", "RATTLE_COMPILER.sha256", "RATTLE_REVISION",
    "boros/_version.py", "boros/__init__.py", "boros/__main__.py", "boros/data.py", "boros/network.py", "boros/runtime.py",
    "boros/_transport.py", "boros/_layout.py", "boros/_mask.py", "boros/_graph.py", "boros/tensor.py", "boros/autograd.py",
    "boros/nn/__init__.py", "boros/nn/functional.py", "boros/nn/_spatial.py", "boros/nn/_attention.py",
    "boros/nn/_transformer.py", "boros/nn/utils.py",
    "boros/utils/__init__.py", "boros/utils/data.py",
    "boros/safetensors.py", "boros/checkpoints.py", "boros/graph_run.py",
    "boros/datasets.py", "examples/mnist/checked.py",
    "boros/classification.py", "boros/submission.py", "boros/optim.py", "boros/wide.py",
    "boros_run/__init__.py", "boros_run/_resources.py", "boros_run/_programs.py", "boros_run/__main__.py", "boros_run/requirements.txt",
    "boros_run/records.py", "boros_run/signing.py", "boros_run/protocol.py", "boros_run/execution.py",
    "verify/__init__.py", "verify/packet.py", "verify/differences.py",
    "examples/csv/train.csv", "examples/csv/predict.csv", "examples/__init__.py",
    "examples/classify/checked.py", "examples/classify/demo.py",
    "examples/classify/export.py", "examples/classify/viewer.html",
    "examples/handoff/check.py", "examples/handoff/handoff.py",
)
LAUNCH = """#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$(readlink -f -- "$0")")/.." && pwd -P)
exec python3 -I -B "$root/entry.py" {module} "$@"
"""
ENTRY = """# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import runpy
import sys

if sys.version_info < (3, 11):
    sys.exit("Boros requires Python 3.11 or newer")
sys.path.insert(0, str(Path(__file__).resolve().parent))
module = sys.argv.pop(1)
if module not in ("boros", "boros_run"):
    sys.exit("unknown entry point")
runpy.run_module(module, run_name="__main__", alter_sys=True)
"""
README = """# Boros CPU runtime

Requires x86-64 Linux with AVX2, Python 3.11+ and GNU coreutils.
Check the package and its origin independently before running code.
From this directory, verify that the files still match its manifest and try a fit.

    sha256sum -c SHA256SUMS
    bin/boros doctor
    run=$(mktemp -d)
    bin/boros train examples/csv/train.csv --seed 0 --outputs 1 --lr .25 --epochs 4 --out "$run/line.bnet"
    bin/boros verify "$run/line.bnet" examples/csv/train.csv
    bin/boros predict "$run/line.bnet" examples/csv/predict.csv

The expected predictions are 2.8125 and -0.9375. Model files are data.
Keep signing keys and the trusted checkpoint digest separate from the model.
Signed checkpoints and bin/boros-run require cryptography in the Python environment.
Install boros_run/requirements.txt in a virtual environment for those features.

Try the full classifier and inspect the replay in an offline viewer.

    bin/boros digits --out "$run/digits"

The command fetches UCI Optdigits unless you pass --archive /path/to/optdigits.zip.
Open digits.html in the new directory. It includes all test images and the
trained model. Add --handoff for a second run with three local signing workers.
The output includes an intentionally incorrect checkpoint for replay tests.
The Python helpers in examples/classify are dependencies of this command.

The CPU programs match the pinned Rattle verdicts. Python, dataset selection,
file handling, signatures and metrics are outside those proofs. This manifest
is a consistency check. Anyone who can replace the package can replace the
manifest too. Only use executables and Python packages from trusted sources.

https://github.com/RattleSolana/boros
"""


def programs(directory):
    checked = {}
    for name, target in TARGETS.items():
        path = directory / name if directory else ROOT / "bazel-bin" / target / name
        pin = (ROOT / target / "verdict.sha256").read_text(encoding="ascii").strip()
        data = path.read_bytes()
        if not data or sha256(data).hexdigest() != pin:
            raise ValueError(f"{name} differs from the pinned verdict")
        verdict = path.with_suffix(".verdict")
        if (directory is None or verdict.exists()) and verdict.read_bytes() != data:
            raise ValueError(f"{name} differs from its verdict file")
        if path.with_suffix(".verdict.axioms").exists():
            raise ValueError(f"unexpected axiom list for {name}")
        checked[name] = data
    return checked


def payload(checked):
    """Allowlist shared by the portable kit and Python wheel."""
    for name in FILES:
        yield name, (ROOT / name).read_bytes(), False
    for name, target in TARGETS.items():
        yield f"runtime/{name}", checked[name], True
        pin = f"{target}/verdict.sha256"
        yield pin, (ROOT / pin).read_bytes(), False


def bundle(out, checked):
    def add(name, data, program=False):
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        path.chmod(0o755 if program else 0o644)

    out.mkdir(mode=0o700)
    try:
        for name, data, program in payload(checked):
            add(name, data, program)
        add("README.md", README.encode())
        add("entry.py", ENTRY.encode())
        for module in ("boros", "boros_run"):
            add("bin/" + module.replace("_", "-"), LAUNCH.format(module=module).encode(), True)
        manifest = "".join(f"{sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out)}\n"
                           for f in sorted(out.rglob("*")) if f.is_file())
        add("SHA256SUMS", manifest.encode("ascii"))
    except BaseException:
        shutil.rmtree(out)
        raise
    print(f"Created {out}. Run {out}/bin/boros doctor to check your environment.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, nargs="?", help="a new directory")
    cli.add_argument("--check", action="store_true", help="only check program bytes")
    cli.add_argument("--verified", type=Path, help="use the verified/ directory from scripts/check.sh")
    args = cli.parse_args()
    if args.check == (args.output is not None):
        cli.error("choose a new directory or --check")
    if sys.version_info < (3, 11):
        cli.error("Boros requires Python 3.11 or newer")
    try:
        checked = programs(args.verified)
        if args.check:
            print(f"{len(checked)} runtime programs match pinned verdicts")
        else:
            bundle(args.output, checked)
    except (ValueError, OSError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
