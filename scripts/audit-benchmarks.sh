#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Recompute numerical references and check evidence using just Python 3.11+.
set -eu
cd "$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)"
export PYTHONOPTIMIZE=0
python3 -B benchmark/validate.py
python3 -B check/compiled.py
python3 -B benchmark/threads/validate.py
python3 -B benchmark/threads/test_validate.py
python3 -B benchmark/digits/validate.py
python3 -B benchmark/indexed/audit.py
python3 -B benchmark/permutation/audit.py
