#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate matched one- and two-core runs against ordered scalar products."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

from audit import check, require, FILES

HERE = Path(__file__).resolve().parent
JOBS = ((8, 16, 8), (127, 512, 255), (256, 256, 256), (512, 512, 512), (1024, 1024, 1024))
SEED = 961
WARMUPS = 3
CYCLES = 15


def verify(record, threads, previous):
    require(record["format"] == "boros-graph-products-1" and record["dtype"] == "binary64"
            and record["warmups"] == WARMUPS, "invalid protocol")
    require(len(record["affinity"]) == len(set(record["affinity"])) == threads
            and len(record["siblings"]) == len(set(record["siblings"])) == threads
            and record["torch_threads"] == record["boros_threads"] == threads
            and record["torch_interop"] == 1 and record["omp_wait_policy"] == "PASSIVE",
            "unexpected CPU settings")
    require(record["driver"] == sha256((HERE/"parallel.py").read_bytes()).hexdigest(),
            "driver changed")
    require(re.fullmatch("[a-f0-9]{64}", record["program"]), "invalid worker pin")
    for case, shape in zip(record["cases"], JOBS, strict=True):
        key = (1, 1, *shape)
        require(tuple(case["batch_heads_m_k_n"]) == key and case["seed"] == SEED, "wrong job")
        # Reuse the digest that audit.py checks with three scalar products.
        # Compute any new shape once, then require equal bytes for both budgets.
        known = previous.get(key)
        if known is not None:
            for field in ("inputs_sha256", "boros_outputs_sha256"):
                require(case[field] == known[field], f"{field} differs")
        check(case, ("boros", "torch"), blocks=CYCLES, recompute=known is None)
        previous[key] = case


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("parallel", type=Path)
    parser.add_argument("--sha256", nargs=2, metavar=("SERIAL", "PARALLEL"))
    args = parser.parse_args()
    original = (HERE/"session.json").read_bytes()
    require(sha256(original).hexdigest() == FILES["session.json"], "reference changed")
    previous = {tuple(c["batch_heads_m_k_n"]): c for c in json.loads(original)["cases"]}
    saved = []
    for i, path in enumerate((args.serial, args.parallel)):
        raw = path.read_bytes()
        if args.sha256:
            require(sha256(raw).hexdigest() == args.sha256[i], f"changed {path.name}")
        record = json.loads(raw)
        verify(record, i + 1, previous)
        saved.append(record)
    a, b = saved
    for key in ("cpu", "program", "boros", "python", "torch", "mkl"):
        require(a[key] == b[key], f"different {key}")
    require(a["affinity"] == b["affinity"][:1] and a["siblings"] == b["siblings"][:1],
            "first CPU differs")
    print("M × K × N | Boros 1 | Torch 1 | Boros 2 | Torch 2 | Boros speedup")
    for shape, x, y in zip(JOBS, a["cases"], b["cases"], strict=True):
        left, right = x["median_ms"], y["median_ms"]
        print(" × ".join(map(str, shape)), f'{left["boros"]:.3f}', f'{left["torch"]:.3f}',
              f'{right["boros"]:.3f}', f'{right["torch"]:.3f}',
              f'{left["boros"]/right["boros"]:.2f}×', sep=" | ")


if __name__ == "__main__":
    main()
