#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Historical results must be checked against the exact sources they measured.
set -eu
export PYTHONOPTIMIZE=0
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
revision=a778704d59aecf12e9d5fb05aa3f27a86d90e28e
if [ "$#" -gt 1 ]; then
    echo "usage: sh scripts/audit-benchmarks.sh [CPU_ALPHA_SOURCE]" >&2
    exit 2
fi
if [ "$#" -eq 1 ]; then
    source_dir=$(CDPATH='' cd -- "$1" && pwd -P)
elif git -C "$root" cat-file -e "$revision^{commit}" 2>/dev/null; then
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/boros-audit.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    trap 'exit 1' HUP INT TERM
    git -C "$root" archive --format=tar --output="$tmp/archive.tar" "$revision"
    tar -xf "$tmp/archive.tar" -C "$tmp"
    source_dir=$tmp
else
    echo "Pass the unpacked source for $revision or use a clone with that commit." >&2
    exit 1
fi

# Compare the published records in this checkout before running the original
# numerical references, source manifests and negative controls.
for dir in benchmark benchmark/compiled benchmark/threads benchmark/digits benchmark/indexed benchmark/permutation
do
    cmp "$root/$dir/results.json" "$source_dir/$dir/results.json"
done
(
    cd "$source_dir"
    python3 -B benchmark/validate.py
    python3 -B check/compiled.py
    python3 -B benchmark/threads/validate.py
    python3 -B benchmark/threads/test_validate.py
    python3 -B benchmark/digits/validate.py
    python3 -B benchmark/indexed/audit.py
    python3 -B benchmark/permutation/audit.py
)
python3 -B "$root/benchmark/replay/audit.py"
python3 -B "$root/benchmark/mnist/audit.py"
python3 -B "$root/benchmark/mlp/audit.py"
python3 -B "$root/benchmark/graph/audit.py"
python3 -B -S "$root/benchmark/density/audit.py" "$root/benchmark/density/results.json" --sha256 e4b69f026102c4880a5babd262638e41b257abc6db69bde4def880ab82c98e1c
python3 -B "$root/benchmark/mlp/audit.py" "$root/benchmark/mlp/worker.json"
python3 -B -S "$root/benchmark/models/audit.py" "$root/benchmark/models/results.json" --sha256 d0d3c3defe97fe92f856c00222ca8c6907fc321db3b45645317b68f9cd99bbb7
python3 -B -S "$root/benchmark/throughput.py" --check
python3 -B -S "$root/benchmark/graph/parallel_audit.py" "$root/benchmark/graph/one_core.json" "$root/benchmark/graph/two_cores.json" --sha256 af13badb43399e6928f5b7743b7aa612e18c58d080eba3f0a5cef481889c7ae7 0de3f5c3450f2ae9dc25eb69e9f824f7ed4e067b3a0cba11a25580468c25aac0
