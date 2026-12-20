# SPDX-License-Identifier: Apache-2.0
"""Shared constants and source manifest for the PRM1 comparison."""

from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from indexed import audit as indexed_audit
from indexed import compare as indexed
import packet
from packet import baseline, require, sha
import run as digits  # benchmark/digits/run.py, selected by indexed/packet.py

# Select the project's verify package ahead of check/verify.py.
sys.path.insert(0, str(ROOT))

PRM = ROOT / "examples/permutation"
REQUEST = struct.pack("<4sHHI", b"PRM1", 3823, 120, 1709)
SIZE = 3823 * 120 * 2
OUTPUT_SHA = "7f1d7b736d90469d6a01c5ade56330c8ef5d96789891c3dbb3bcffcc7e49adca"
FAST = {"sdk": "indexed", "prm_manual": "manual", "prm_autograd": "autograd"}
METHODS = (*packet.METHODS, *FAST)


def order(index):
    """Balance both position and immediate predecessor in every eight rounds."""
    if index == -1:
        return list(METHODS)
    return [METHODS[(index + j) % 8] for j in (0, 1, -1, 2, -2, 3, -3, 4)]


def sources():
    """Record only the extra dependencies beyond the original indexed comparison."""
    paths = [ROOT / name for name in (
        "boros/__init__.py", "boros/data.py", "boros/network.py", "boros/runtime.py",
        "boros_run/__init__.py", "boros_run/records.py", "verify/__init__.py", "verify/packet.py",
        "verify/differences.py",
        "benchmark/digits/validate.py", "benchmark/indexed/audit.py",
        "benchmark/permutation/experiment.py", "benchmark/permutation/measure.py",
    )]
    paths.extend(p for p in PRM.rglob("*")
                 if p.suffix in (".rt", ".antt") or p.name in ("BUILD.bazel", "verdict.sha256"))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}
