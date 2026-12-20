#!/bin/sh
set -eu
[ "$#" -eq 2 ] || { echo "usage: sh examples/linear/build.sh /path/to/rattle /absolute/output/path" >&2; exit 2; }
root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
exec sh "$root/scripts/build-crate.sh" "$1" "$2" baseline linear_example examples/linear/src/main.rt
