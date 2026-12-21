#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Create a standalone Bazel module with Boros and Rattle as external dependencies.
set -eu
unset CDPATH
if [ "$#" -ne 2 ]; then
    echo "usage: sh scripts/new-project.sh RATTLE_ROOT NEW_DIRECTORY" >&2
    exit 2
fi
boros=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
rattle=$(cd -- "$1" && pwd -P)
template=$boros/scripts/templates/new-project
if [ -e "$2" ] || [ -L "$2" ]; then
    echo "Choose a new project directory. The destination already exists." >&2
    exit 1
fi
project=$(realpath -m -- "$2")
case "$project/" in
    "$boros/"*|"$rattle/"*)
        echo "Choose a project directory outside both Boros and Rattle." >&2
        exit 1 ;;
esac

sh "$boros/scripts/check-rattle.sh" "$rattle"
mkdir -- "$2"
cd -- "$project"
mkdir src proofs third_party
cp "$boros/.bazelversion" "$boros/MODULE.bazel.lock" .
cp "$template/MODULE.bazel.in" MODULE.bazel
cp "$template/BUILD.bazel.in" BUILD.bazel
cp "$template/main.rt" src/main.rt
cp "$template/Lib.antt" proofs/Lib.antt
cp "$template/verify.sh" .
printf '%s\n' '/bazel-*' '/third_party/' > .gitignore
printf '%s\n' 'third_party' > .bazelignore
ln -sr -- "$boros" third_party/boros
ln -sr -- "$rattle/rattle" third_party/rattle

printf 'Created %s\nRun sh verify.sh there, then edit src/main.rt.\n' "$project"
