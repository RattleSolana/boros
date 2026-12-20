#!/bin/sh
set -eu
[ "$#" -eq 2 ] || { echo "usage: sh examples/classify/build.sh RATTLE_ROOT OUTPUT" >&2; exit 2; }
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
exec sh "$root/scripts/build-crate.sh" "$1" "$2" optimized classify examples/classify/src/main.rt
