#!/bin/sh
# Build the same Boros and Candle targets as the main benchmark.
set -eu
[ "$#" -eq 2 ] || { echo "usage: sh benchmark/compiled/run.sh RATTLE_ROOT NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
mkdir -- "$2"
out=$(CDPATH= cd -- "$2" && pwd -P)
export BOROS_STRICT_TOOLCHAIN=1
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$out/cargo-target"}
sh "$here/../build.sh" "$1" "$out/optimized" optimized
sh "$here/../candle/build.sh" "$out/candle"
python3 -B "$here/run.py" "$out"
python3 -B "$here/../../check/compiled.py" "$out/results.json" --binaries "$out"
