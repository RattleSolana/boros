#!/bin/sh
# Point third_party/rattle at a checkout of https://github.com/anthropics/rattle.
# Pass either the git root or the inner rattle/ directory (the Bazel module).

set -eu

if [ $# -ne 1 ]; then
    echo "usage: scripts/link-rattle.sh /path/to/anthropics/rattle" >&2
    exit 2
fi

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
root=$(CDPATH= cd -- "$1" && pwd -P)
if [ -f "$root/rattle/MODULE.bazel" ]; then
    target=$root/rattle
elif [ -f "$root/MODULE.bazel" ] && [ -f "$root/bazel/rules.bzl" ]; then
    target=$root
    root=$(dirname "$root")
else
    echo "no MODULE.bazel in $root or $root/rattle" >&2
    exit 1
fi

sh "$repo/scripts/check-rattle.sh" "$root"
cd "$repo"
mkdir -p third_party
if [ -e third_party/rattle ] || [ -L third_party/rattle ]; then
    if [ "$(readlink -f third_party/rattle)" = "$target" ]; then
        exit 0
    fi
    echo "third_party/rattle already points elsewhere. Move it aside to select a new checkout." >&2
    exit 1
fi
ln -s "$target" third_party/rattle
echo "linked third_party/rattle -> $target"
