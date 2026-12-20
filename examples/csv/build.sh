#!/bin/sh
set -eu
[ "$#" -eq 2 ] || { echo "usage: sh examples/csv/build.sh RATTLE_ROOT OUTPUT" >&2; exit 2; }
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
exec sh "$root/scripts/build-crate.sh" "$1" "$2" optimized boros_cli examples/csv/src/main.rt
