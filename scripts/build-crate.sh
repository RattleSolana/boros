#!/bin/sh
# Build a single experimental program with the shared, unproved crate graph.
set -eu
[ "$#" -eq 5 ] || { echo "usage: $0 RATTLE_ROOT OUTPUT baseline|optimized CRATE SOURCE" >&2; exit 2; }
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
sh "$root/scripts/check-rattle.sh" "$1"
r=$(CDPATH= cd -- "$1" && pwd -P)/rattle
case "$3" in
    baseline) mode=--baseline ;;
    optimized) mode=-O3 ;;
    *) echo "unknown build mode: $3" >&2; exit 2 ;;
esac
case "$2" in /*) out=$2 ;; *) out=$PWD/$2 ;; esac
cd "$root"
exec "$r/build/rattle" build --unproved "$mode" --threads 1 --crate-name "$4" --output "$out" \
    --library-crates core,os,access,heap,global,alloc,std \
    "core=$r/library/core/src/lib.rt" \
    "os=$r/library/os/src/lib.rt,core" \
    "access=$r/library/access/src/lib.rt,core,os" \
    "heap=$r/library/heap/src/lib.rt,core,access,os" \
    "global=$r/library/global/src/lib.rt,core" \
    "alloc=$r/library/alloc/src/lib.rt,core,global" \
    "std=$r/library/std/src/lib.rt,core,access,alloc,global,heap,os" \
    linalg=rattle/linalg/src/lib.rt,core,std \
    checkpoint=rattle/checkpoint/src/lib.rt,linalg,core,std \
    kernel=rattle/kernel/src/lib.rt,linalg,core,std \
    nn=rattle/nn/src/lib.rt,kernel,linalg,checkpoint,core,std \
    "$4=$5,nn,kernel,linalg,checkpoint,core,std"
