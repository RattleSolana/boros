#!/bin/sh
# Check the source revision and host used by all builds.
set -eu
if [ "$#" -ne 1 ]; then
    echo "usage: $0 /path/to/rattle/repository" >&2
    exit 2
fi
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
case "$(uname -s):$(uname -m)" in
    Linux:x86_64) ;;
    *) echo "Rattle builds require x86-64 Linux" >&2; exit 1 ;;
esac
if ! grep -qw avx2 /proc/cpuinfo; then
    echo "Rattle requires a CPU with AVX2" >&2
    exit 1
fi
actual=$(git -C "$1" rev-parse --verify HEAD 2>/dev/null) || {
    echo "Rattle must be a Git checkout to check its revision" >&2
    exit 1
}
expected=$(cat "$repo/RATTLE_REVISION")
if [ "$actual" != "$expected" ]; then
    echo "Rattle revision mismatch: expected $expected, got $actual" >&2
    exit 1
fi
if ! git -C "$1" diff --quiet || ! git -C "$1" diff --cached --quiet; then
    echo "Rattle has tracked modifications. Use a clean checkout." >&2
    exit 1
fi
if [ ! -x "$1/rattle/build/rattle" ]; then
    echo "missing bootstrapped compiler: $1/rattle/build/rattle" >&2
    exit 1
fi
# A release run also fingerprints the bootstrapped compiler. Rebuilding the
# same source on another system can produce different bytes.
if [ "${BOROS_STRICT_TOOLCHAIN:-0}" = 1 ]; then
    untracked=$(git -C "$1" ls-files --others --exclude-standard -- rattle antt)
    if [ -n "$untracked" ]; then
        echo "Release checks require a clean Rattle and AnTT source tree" >&2
        exit 1
    fi
    (cd "$1/rattle" && sha256sum --check "$repo/RATTLE_COMPILER.sha256")
fi
