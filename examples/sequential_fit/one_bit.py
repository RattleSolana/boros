#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the one-bit test on the official Optdigits split. No model is overwritten."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import digits

HERE = Path(__file__).resolve().parent
BIN = HERE.parents[1] / "bazel-bin/examples/sequential_fit"
TEST = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pinned(name, path):
    actual = sha(path.read_bytes())
    require(actual == (HERE / name / "verdict.sha256").read_text().strip(),
            f"{name} does not match the checked executable")
    return actual


def program(binary, stream, expected):
    stream.seek(0)
    run = subprocess.run([binary], stdin=stream, capture_output=True, timeout=300)
    require(run.returncode == expected and not run.stderr,
            f"{binary.name} expected exit {expected}, received {run.returncode}")
    return run.stdout


def scores(binary, model, features):
    """Collect the exact 10 binary64 scores for each test row from PRD1."""
    output = bytearray()
    for i in range(0, len(features), 64):
        batch = features[i:i + 64]
        pixels = b"".join(struct.pack("<64d", *(int(v)/16 for v in row.split(b",")))
                          for row in batch)
        request = struct.pack("<4s4B", b"PRD1", 2, len(batch), 64, 0) + pixels + model
        raw = subprocess.check_output([binary], input=request, timeout=30)
        require(len(raw) == len(batch) * 80, "malformed prediction output")
        output.extend(raw)
    labels = [str(row.index(max(row))).encode("ascii")
              for row in struct.iter_unpack("<10d", output)]
    return labels, output


def experiment(args, tmp):
    train_sha = pinned("train_net", args.trainer)
    verify_sha = pinned("verify_net", args.verifier)
    predict_sha = pinned("predict_net", args.predictor)
    test = (args.demo / "test.csv").read_bytes()
    require(sha(test) == TEST, "expected the official Optdigits test split")
    features, labels = zip(*(line.rsplit(b",", 1) for line in test.splitlines()))
    pixels = tmp / "pixels.csv"
    pixels.write_bytes(b"\n".join(features) + b"\n")
    print("Boros  /  Rattle  /  UCI Optdigits", flush=True)
    print(f"Training 64 → 64 → 10 on {digits.ROWS:,} images for {digits.UPDATES:,} updates", flush=True)
    with tempfile.TemporaryFile() as stream:
        digits.request(args.demo / "train.csv", None, stream)
        stream.seek(0)
        fit_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        original = program(args.trainer, stream, 0)
        header = struct.pack("<8sI", b"BOROSDG1", digits.EPOCHS)
        require(len(original) == 38500 and header + original == (args.demo / "digits.bin").read_bytes(),
                "trainer did not reproduce the reference model")
        print(f"Reproduced all {len(original):,} parameter bytes", flush=True)
        changed = bytearray(original)
        changed[-8] ^= 1  # The last binary64 bias is little-endian.
        changed = bytes(changed)
        bit_count = sum((a ^ b).bit_count() for a, b in zip(original, changed, strict=True))
        require(bit_count == 1, "expected a one-bit difference")
        print(f"Last bias   {original[-8]:08b} → {changed[-8]:08b}  (low byte)", flush=True)

        def predictions(data):
            candidate = tmp / "candidate.bin"
            candidate.write_bytes(header + data)
            raw = subprocess.check_output([args.classifier.resolve(), "predict", candidate, pixels],
                                          timeout=30)
            values = raw.splitlines()
            require(len(values) == len(labels) and all(v in b"0123456789" and len(v) == 1 for v in values),
                    "expected one digit per test image")
            winners, raw_scores = scores(args.predictor, data, features)
            require(values == winners, "classifier and PRD1 disagree")
            return values, sum(a == b for a, b in zip(values, labels, strict=True)), raw_scores

        before, correct, first = predictions(original)
        after, edited_correct, second = predictions(changed)
        changed_scores = [i for i in range(len(first) // 8)
                          if first[8*i:8*i+8] != second[8*i:8*i+8]]
        require(all(i % 10 == 9 for i in changed_scores), "a different class score changed")
        print(f"Changed raw scores   {len(changed_scores):,} / {len(first)//8:,}", flush=True)
        same = sum(a == b for a, b in zip(before, after, strict=True))
        print(f"Same predicted labels   {same:,} / {len(labels):,}", flush=True)
        print(f"Test accuracy   {correct/len(labels):.2%} → {edited_correct/len(labels):.2%}", flush=True)
        require(same == len(labels) == 1797 and correct == edited_correct == 1732
                and len(changed_scores) == 1644,
                "observed labels or accuracy differ from the published experiment")

        # Only the magic and the appended result differ between FIT1 and SEQ1.
        stream.seek(0)
        stream.write(b"SEQ1")
        start = stream.seek(0, 2)
        trials = []
        for name, data, code in (("original", original, 0), ("edited", changed, 1)):
            stream.seek(start)
            stream.write(data)
            stream.seek(0)
            request_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            require(not program(args.verifier, stream, code), "unexpected replay output")
            verdict = "ACCEPTED" if code == 0 else "REJECTED"
            print(f"verify_net   {name:8}   {verdict}   exit {code}", flush=True)
            trials.append({
                "candidate": name, "parameter_sha256": sha(data),
                "last_bias_bits": f"{int.from_bytes(data[-8:], 'little'):064b}",
                "last_bias_decimal": repr(struct.unpack("<d", data[-8:])[0]),
                "seq1_sha256": request_digest, "exit": code,
            })
    return {
        "dataset": "UCI Optdigits", "training_rows": digits.ROWS, "test_rows": len(labels),
        "train_sha256": digits.TRAIN_SHA256, "test_sha256": TEST,
        "epochs": digits.EPOCHS, "updates": digits.UPDATES, "parameter_bytes": len(original),
        "changed_bits": bit_count, "identical_labels": same, "correct": [correct, edited_correct],
        "labels_sha256": [sha(b"\n".join(items) + b"\n") for items in (before, after)],
        "train_net_sha256": train_sha, "verify_net_sha256": verify_sha,
        "predict_net_sha256": predict_sha, "scores_sha256": [sha(first), sha(second)],
        "scores": len(first) // 8, "changed_scores": len(changed_scores),
        "first_image": {
            "winning_digit": int(before[0]),
            "winning_score": repr(max(struct.unpack("<10d", first[:80]))),
            "class_9_score": [repr(struct.unpack("<d", stream[72:80])[0])
                              for stream in (first, second)],
        },
        "classifier_sha256": sha(args.classifier.read_bytes()), "fit1_sha256": fit_digest,
        "replays": trials,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("demo", type=Path, help="directory produced by examples/classify/demo.py")
    cli.add_argument("--classifier", type=Path, required=True, help="trusted local classify executable")
    cli.add_argument("--trainer", type=Path, default=BIN / "train_net/train_net")
    cli.add_argument("--predictor", type=Path, default=BIN / "predict_net/predict_net")
    cli.add_argument("--verifier", type=Path, default=BIN / "verify_net/verify_net")
    cli.add_argument("--out", type=Path, help="save the observed record to a new JSON file")
    args = cli.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="boros-one-bit-") as tmp:
            result = experiment(args, Path(tmp))
        if args.out:
            with args.out.open("x", encoding="utf-8") as output:
                json.dump(result, output, indent=2)
                output.write("\n")
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
