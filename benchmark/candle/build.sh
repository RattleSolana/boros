#!/bin/sh
# Respect an existing Cargo target directory, including a disposable build root.
set -eu
[ "$#" -eq 1 ] || { echo "usage: $0 OUTPUT" >&2; exit 2; }
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
target=${CARGO_TARGET_DIR:-"$here/target"}
cargo build --release --locked --jobs 2 --manifest-path "$here/Cargo.toml" --target-dir "$target"
cp "$target/release/boros-candle-bench" "$1"
python3 -B "$here/../manifest.py" candle "$1"
