#!/bin/sh
set -eu
[ "$#" -eq 3 ] || { echo "usage: $0 RATTLE_ROOT OUTPUT baseline|optimized" >&2; exit 2; }
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
sh "$root/scripts/build-crate.sh" "$1" "$2" "$3" benchmark benchmark/src/main.rt
python3 -B "$root/benchmark/manifest.py" "$3" "$2" --rattle "$1"
