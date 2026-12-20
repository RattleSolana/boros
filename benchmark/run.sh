#!/bin/sh
# Build and compare all variants sequentially on x86-64 Linux.
set -eu
case $# in
    2|3) ;;
    *) echo "usage: $0 RATTLE_ROOT NEW_OUTPUT_DIRECTORY [SAMPLES]" >&2; exit 2 ;;
esac
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
mkdir -- "$2"
out=$(CDPATH= cd -- "$2" && pwd -P)
export BOROS_STRICT_TOOLCHAIN=1
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$out/cargo-target"}
sh "$here/build.sh" "$1" "$out/baseline" baseline
sh "$here/build.sh" "$1" "$out/optimized" optimized
sh "$here/candle/build.sh" "$out/candle"
python3 -B "$here/compare.py" "$out/optimized" --build-mode optimized \
    --also-baseline "$out/baseline" --candle "$out/candle" --require-all \
    --samples "${3:-18}" --json "$out/results.json"
