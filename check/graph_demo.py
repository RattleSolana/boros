#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the Transformer result and diagnose the edit without a reference file."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-B"]


def test(folder):
    out = folder / "test"
    subprocess.run([*PY, "-m", "examples.graph_train.replay", "sequence", out], cwd=ROOT, check=True)
    expected = (ROOT / "examples/graph_train/sequence.json").read_bytes()
    if expected != (out / "evidence.json").read_bytes():
        raise AssertionError("Transformer evidence changed")
    if find_spec("torch") and find_spec("safetensors"):
        subprocess.run([*PY, ROOT / "examples/sequence/check_torch.py", "--one-bit", out], check=True)
    edit = json.loads(expected)["one_bit"]
    # Remove all generated reference outputs before asking another process.
    for path in out.iterdir():
        if path.name not in ("last.gtr", "edited.safetensors"):
            path.unlink()
    result = subprocess.run([*PY, ROOT / "examples/graph_train/one_bit.py", "last.gtr",
                             "edited.safetensors", "--expect", edit["request_sha256"]],
                            cwd=out, stdout=subprocess.PIPE)
    if result.returncode != 1 or json.loads(result.stdout) != edit["first_difference"]:
        raise AssertionError("isolated diagnosis failed")
    print("Transformer replay located bit 63 from just the pinned request and proposed claim")


if __name__ == "__main__":
    if os.environ.get("BOROS_BIN_DIR"):
        os.environ["BOROS_BIN_DIR"] = str(Path(os.environ["BOROS_BIN_DIR"]).resolve())
    with TemporaryDirectory(prefix="boros-reversal-") as scratch:
        test(Path(scratch))
