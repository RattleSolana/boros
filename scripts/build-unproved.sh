#!/bin/sh
# Build the examples for experimentation. No proofs are checked.
set -eu
[ "$#" -eq 2 ] || { echo "usage: $0 /path/to/rattle/repository /path/to/output-directory" >&2; exit 2; }
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
mkdir -p "$2"
out=$(CDPATH= cd -- "$2" && pwd)
for program in demo train linear_example autodiff_example; do
    case "$program" in
        linear_example) source=examples/linear/src/main.rt ;;
        autodiff_example) source=examples/autodiff/src/main.rt ;;
        *) source=examples/$program/src/main.rt ;;
    esac
    sh "$repo/scripts/build-crate.sh" "$1" "$out/$program" baseline "$program" "$source"
done
sh "$repo/examples/csv/build.sh" "$1" "$out/boros"
sh "$repo/examples/classify/build.sh" "$1" "$out/classify"
