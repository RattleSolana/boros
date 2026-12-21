#!/bin/sh
# Build the typed CPU library without proofs for executable differential tests.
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
    boros=rattle/boros/src/lib.rt,linalg,checkpoint,core,std \
    backward=rattle/backward/src/lib.rt,boros,linalg,core,std \
    parallel=rattle/parallel/src/lib.rt,boros,linalg,core,std \
    sequential=rattle/sequential/src/lib.rt,boros,backward,core,std \
    momentum=rattle/momentum/src/lib.rt,boros,backward,core,std \
    "$4=$5,boros,backward,parallel,sequential,momentum,linalg,checkpoint,core,std"
