#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Build in this project, compare the executable with its verdict, then run it.
set -eu
unset CDPATH
case $# in
    0) ;;
    1) set -- "--output_base=$(realpath -m -- "$1")" ;;
    *) echo "usage: sh verify.sh [BAZEL_OUTPUT_BASE]" >&2; exit 2 ;;
esac
cd -- "$(dirname -- "$0")"
if [ ! -d third_party/boros ] || [ ! -d third_party/rattle ]; then
    echo "Link third_party/boros and third_party/rattle to the two Bazel modules first." >&2
    exit 1
fi
rattle=$(dirname -- "$(realpath -- third_party/rattle)")
sh third_party/boros/scripts/check-rattle.sh "$rattle"
bazel --ignore_all_rc_files --batch "$@" build --jobs=1 --lockfile_mode=error --color=no //:forecast

program=bazel-bin/forecast
if [ ! -s "$program.verdict" ] || ! cmp -s "$program" "$program.verdict"; then
    echo "The executable must match a nonempty Rattle verdict." >&2
    exit 1
fi
if [ -e "$program.verdict.axioms" ]; then
    echo "Unexpected verdict axiom list." >&2
    exit 1
fi
"$program"
echo "Verified forecast exited successfully."
sha256sum "$program"
