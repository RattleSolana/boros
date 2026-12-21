#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Build a verified runtime from source. Optionally assemble a portable directory.
set -eu
case $# in
    1|2) ;;
    *) echo 'usage: sh scripts/build-runtime.sh RATTLE_ROOT [NEW_DIRECTORY]' >&2; exit 2 ;;
esac
if [ "$#" -eq 2 ] && { [ -e "$2" ] || [ -L "$2" ]; }; then
    echo 'choose a new runtime directory' >&2
    exit 2
fi
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
export BOROS_STRICT_TOOLCHAIN=1
unset BOROS_BIN_DIR
sh "$root/scripts/link-rattle.sh" "$1"
(
    cd "$root"
    set -- --ignore_all_rc_files --max_idle_secs=180
    if [ -n "${BOROS_BAZEL_BASE:-}" ]; then
        set -- "$@" "--output_base=$BOROS_BAZEL_BASE"
    fi
    bazel "$@" build --jobs=1 --lockfile_mode=error \
        //examples/sequential_fit/train_net //examples/sequential_fit/predict_net \
        //examples/sequential_fit/verify_net //examples/sequential_fit/diff_net \
        //examples/indexed_fit //examples/indexed_verify_net //examples/permutation //examples/classify_net \
        //examples/dense_net //examples/dense_verify //examples/dense_predict //examples/dense_diff \
        //examples/graph //examples/graph_session //examples/graph_train //examples/linear_fit //verify
    python3 -I -B scripts/package-runtime.py --check
)
if [ "$#" -eq 2 ]; then
    python3 -I -B "$root/scripts/package-runtime.py" "$2"
fi
