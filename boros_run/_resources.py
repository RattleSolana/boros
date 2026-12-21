# SPDX-License-Identifier: Apache-2.0
"""Shared runtime paths and format helpers for source, portable and wheel installs."""

from pathlib import Path

_HERE = Path(__file__).resolve().parent
INSTALLED = (_HERE / "_data" / "RATTLE_REVISION").is_file()
ROOT = _HERE / "_data" if INSTALLED else _HERE.parent

# Keep generic names such as "verify" and "examples" out of site-packages.
if INSTALLED:
    from ._data.verify.differences import explain
    from ._data.verify.packet import BOUND, HEADER, MAX_LAYER, Batch, layer, pack, read, size, zeros
else:
    from verify.differences import explain
    from verify.packet import BOUND, HEADER, MAX_LAYER, Batch, layer, pack, read, size, zeros

__all__ = ["INSTALLED", "ROOT", "BOUND", "HEADER", "MAX_LAYER", "Batch", "explain",
           "layer", "pack", "read", "size", "zeros"]
