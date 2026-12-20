#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline black-box checks for the unproved x86 digit classifier."""

import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile


def run(binary, *args, exit_code=0):
    call = subprocess.run([binary, *args], capture_output=True, text=True, timeout=30)
    if call.returncode != exit_code or (exit_code and not call.stderr):
        raise AssertionError(f"{args}: exit {call.returncode}, stderr {call.stderr!r}")
    return call.stdout


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def random_sequence(seed):
    while True:
        seed = (seed * 48271) % 2147483647
        yield seed


def initial():
    random = random_sequence(12345)

    def layer(inputs, outputs):
        weights = [(next(random) - 2**30) / 2**33 for _ in range(inputs * outputs)]
        return weights, [0.0] * outputs

    return layer(64, 64), layer(64, 10)


def forward(values, params):
    weights, bias = params
    out = [0.0] * len(bias)
    for i, value in enumerate(values):
        for j in range(len(out)):
            out[j] += value * weights[i * len(out) + j]
    return [a + b for a, b in zip(out, bias)]


def infer(pixels, model):
    hidden = [max(0.0, v) for v in forward([p / 16 for p in pixels], model[0])]
    return hidden, forward(hidden, model[1])


def train_epoch(examples):
    """Compute both SGD gradients by hand, with row-ordered binary64 sums."""
    model = initial()
    order = list(range(len(examples)))
    shuffle = random_sequence(1709)
    for i in range(len(order) - 1, 0, -1):
        j = next(shuffle) % (i + 1)
        order[i], order[j] = order[j], order[i]
    for start in range(0, len(order), 64):
        batch = order[start:start + 64]
        gradients = [([0.0] * len(w), [0.0] * len(b)) for w, b in model]
        for index in batch:
            row, label = examples[index]
            hidden, scores = infer(row, model)
            output_grad = [2 * (s - int(k == label)) for k, s in enumerate(scores)]
            hidden_grad = [0.0] * 64
            for i, h in enumerate(hidden):
                if h > 0.0:
                    for j in range(10):
                        hidden_grad[i] += output_grad[j] * model[1][0][i * 10 + j]
            for (dw, db), inputs, grad in (
                (gradients[0], [p / 16 for p in row], hidden_grad),
                (gradients[1], hidden, output_grad),
            ):
                for j, delta in enumerate(grad):
                    db[j] += delta
                    for i, x in enumerate(inputs):
                        dw[i * len(db) + j] += x * delta
        for params, updates in zip(model, gradients):
            for values, grad in zip(params, updates):
                for j, delta in enumerate(grad):
                    values[j] -= (0.0625 / len(batch)) * delta
    return model


def checkpoint(model, epochs):
    output = struct.pack("<8sI", b"BOROSDG1", epochs)
    for weights, bias in model:
        output += struct.pack("<8sBB", b"BOROSLN1", len(weights) // len(bias), len(bias))
        values = list(weights) + list(bias)
        output += struct.pack(f"<{len(values)}d", *values)
    return output


def read_model(path, epochs):
    raw = path.read_bytes()
    first = struct.unpack_from("<4160d", raw, 22)
    second = struct.unpack_from("<650d", raw, 33312)
    model = ((first[:-64], first[-64:]), (second[:-10], second[-10:]))
    require(raw == checkpoint(model, epochs), "wrong checkpoint envelope or layer layout")
    return model


def verify_predictions(binary, work, examples, saved, labelled, epochs):
    model = read_model(saved, epochs)
    predicted = []
    inputs = work / "pixels.csv"
    with inputs.open("w") as f:
        for row, _ in examples:
            f.write(",".join(map(str, row)) + "\n")
            _, scores = infer(row, model)
            predicted.append(max(range(10), key=scores.__getitem__))
    actual = run(binary, "predict", saved, inputs)
    require(actual.splitlines() == list(map(str, predicted)), "prediction mismatch")
    correct = sum(guess == label for guess, (_, label) in zip(predicted, examples))
    output = run(binary, "evaluate", saved, labelled)
    stats = dict(line.split() for line in output.splitlines())
    require(int(stats["epochs"]) == epochs, "wrong epoch count")
    require(int(stats["examples"]) == len(examples), "wrong evaluation count")
    require(int(stats["correct"]) == correct, "wrong correct count")
    require(float(stats["accuracy"]) == correct / len(examples), "wrong accuracy")
    return correct


def offline(binary, work):
    # Deterministic patterns cross the batch boundary and exercise all 10 classes.
    examples = []
    for i in range(67):
        row = [14 * int(j % 10 == i % 10) + (i + j) % 3 for j in range(64)]
        examples.append((row, i % 10))
    train = work / "train.csv"
    train.write_text("".join(",".join(map(str, row + [label])) + "\r\n" for row, label in examples))
    first, resumed, full = (work / n for n in ("first", "resumed", "full"))
    run(binary, "train", train, "1", first)
    expected = checkpoint(train_epoch(examples), 1)
    require(first.read_bytes() == expected, "two SGD steps differ from the binary64 reference")
    run(binary, "resume", first, train, "31", resumed)
    run(binary, "train", train, "32", full)
    require(full.read_bytes() == resumed.read_bytes(), "resumed model differs from full run")
    correct = verify_predictions(binary, work, examples, full, train, 32)
    require(correct == len(examples), f"simple classification regressed to {correct}/67")
    run(binary, "train", train, "1", first, exit_code=1)
    require(first.read_bytes() == expected, "existing file changed")
    run(binary, "predict", full, train, exit_code=1)
    run(binary, "evaluate", full, work / "pixels.csv", exit_code=1)
    run(binary, "train", exit_code=2)
    dest = work / "rejected"
    for epochs in ("0", "-1", "3.5", "1001", "18446744073709551616"):
        run(binary, "train", train, epochs, dest, exit_code=1)
    run(binary, "resume", first, train, "1000", dest, exit_code=1)
    invalid = work / "invalid"
    for raw in (
        b"", b"1,2", b"\xff", b"0" * (2**20 + 1),
        b"0," * 64 + b"10", b"0," * 64 + b"1,2", b"0," * 63 + b"17,0",
        b"0," * 63 + b"-1,0", b"0," * 63 + b"NaN,0",
    ):
        invalid.write_bytes(raw)
        run(binary, "train", invalid, "1", dest, exit_code=1)
    for raw in (
        expected[:-1], expected + b"!", b"?" + expected[1:],
        expected[:8] + bytes(4) + expected[12:],
        expected[:8] + struct.pack("<I", 1001) + expected[12:],
        expected[:12] + b"?" + expected[13:],
        # A valid Linear file of equal byte length but the wrong layer shape.
        expected[:33310] + bytes([24, 26]) + expected[33312:],
        expected[:22] + struct.pack("<d", float("inf")) + expected[30:],
        expected[:-8] + struct.pack("<d", float("nan")),
    ):
        invalid.write_bytes(raw)
        run(binary, "resume", invalid, train, "1", dest, exit_code=1)
    require(not dest.exists(), "invalid inputs produced a checkpoint")
    print("Digit classifier passed offline SGD, checkpoint, resume, prediction and rejection checks")


def real_data(binary, work, demo):
    saved, train, test = (demo / item for item in ("digits.bin", "train.csv", "test.csv"))
    train_digest = "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
    test_digest = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"
    require(hashlib.sha256(train.read_bytes()).hexdigest() == train_digest, "wrong training data")
    require(hashlib.sha256(test.read_bytes()).hexdigest() == test_digest, "wrong test data")
    digest = hashlib.sha256(saved.read_bytes()).hexdigest()
    expected = "106a4b1d3334ce559b1f8cb2345d3bcae81428569ce0af3e7f8bac6222c690d5"
    require(digest == expected, f"120-epoch checkpoint changed: {digest}")
    first, resumed = work / "part", work / "continued"
    run(binary, "train", train, "40", first)
    run(binary, "resume", first, train, "80", resumed)
    require(saved.read_bytes() == resumed.read_bytes(), "40 + 80 epochs differ from 120")
    examples = []
    for line in test.read_text().splitlines():
        row = list(map(int, line.split(",")))
        examples.append((row[:-1], row[-1]))
    correct = verify_predictions(binary, work, examples, saved, test, 120)
    require((len(examples), correct) == (1797, 1732), "held-out accuracy changed")
    print("UCI Optdigits passed all 1,797 predictions, 1,732 correct and 40 + 80 epoch replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="compiled classify executable")
    parser.add_argument("--demo", type=Path, help="also check a complete demo output directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="boros-digits-") as directory:
        work = Path(directory)
        offline(args.binary.resolve(), work)
        if args.demo:
            real_data(args.binary.resolve(), work, args.demo)


if __name__ == "__main__":
    main()
