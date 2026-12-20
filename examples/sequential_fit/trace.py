#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export measured PRD1 scores and hidden-layer activations for a digit visualization."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

from one_bit import BIN, TEST, pinned, require, sha

MODEL = "106a4b1d3334ce559b1f8cb2345d3bcae81428569ce0af3e7f8bac6222c690d5"
SCORES = "c224a36ebe0ba1d4b8edf7fda58ba117f012a7b56939909e804e1fcff0fd7337"


def run(program, batch, layers, depth, count, width):
    header = struct.pack("<4s4B", b"PRD1", depth, count, 64, 0)
    output = subprocess.check_output([program], input=header + batch + layers, timeout=30)
    require(len(output) == 8 * count * width, "unexpected PRD1 result length")
    return output


def trace(directory, predictor):
    pin = pinned("predict_net", predictor)
    test = (directory / "test.csv").read_bytes()
    model = (directory / "digits.bin").read_bytes()
    require(sha(model) == MODEL and sha(test) == TEST, "expected the published demo and UCI split")
    layers = model[12:]
    first, second = layers[:33290], layers[33290:]
    rows = [list(map(int, row.split(b","))) for row in test.splitlines()]
    predictions, events = [], []
    results = hashlib.sha256()
    for i in range(0, len(rows), 64):
        group = rows[i:i+64]
        count = len(group)
        pixels = b"".join(struct.pack("<64d", *(p/16 for p in row[:-1])) for row in group)
        raw = run(predictor, pixels, layers, 2, count, 10)
        results.update(raw)
        # Also execute each layer separately. The ReLU here runs on the host.
        z = run(predictor, pixels, first, 1, count, 64)
        hidden = [tuple(max(value, 0.0) for value in values)
                  for values in struct.iter_unpack("<64d", z)]
        data = b"".join(struct.pack("<64d", *values) for values in hidden)
        require(run(predictor, data, second, 1, count, 10) == raw,
                "instrumented activations do not reproduce the full model scores")
        for j, scores in enumerate(struct.iter_unpack("<10d", raw)):
            label = scores.index(max(scores))
            predictions.append(label)
            events.append({
                "row": i+j+1, "pixels": group[j][:-1], "target": group[j][-1],
                "hidden": hidden[j], "scores": scores, "prediction": label,
            })
    correct = sum(row[-1] == p for row, p in zip(rows, predictions, strict=True))
    require(results.hexdigest() == SCORES and len(rows) == 1797 and correct == 1732,
            "expected the published classifier result")
    return {
        "dataset": "UCI Optdigits (Alpaydin & Kaynak), test split, CC BY 4.0",
        "source": "https://doi.org/10.24432/C50P49",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "changes": "Pixel counts, hidden activations and scores grouped by test image.",
        "model_sha256": MODEL, "test_sha256": TEST, "predictor_sha256": pin,
        "scores_sha256": results.hexdigest(), "correct": correct, "total": len(rows),
        "shape": [64, 64, 10],
        "weights": [struct.unpack("<4096d", first[10:-512]), struct.unpack("<640d", second[10:-80])],
        "biases": [struct.unpack("<64d", first[-512:]), struct.unpack("<10d", second[-80:])],
        "rows": events,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("demo", type=Path)
    cli.add_argument("--out", required=True, type=Path, help="new local JSON file")
    cli.add_argument("--predictor", type=Path, default=BIN / "predict_net/predict_net")
    args = cli.parse_args()
    try:
        record = trace(args.demo, args.predictor)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        print("Matched all 17,970 scores with both complete and split Rattle executions.")
        print(f"Correct {record['correct']}/{record['total']}, scores SHA-256 {record['scores_sha256']}")
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
