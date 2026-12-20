#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check dense stacks, ordered SGD and optional FIT1 training and SEQ1 replay."""

import argparse
import hashlib
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

from backward import bits, forward, pullback
from toolchain import ROOT, build

PRELUDE = r"""
#![dialect(Rust)]
use boros::{Linear, Tensor};
use sequential::{Batch, check_transition, fit, forward, from_bytes, step, to_bytes};
fn model(layers: &[Linear]) {
    for byte in to_bytes(layers) { print!("{} ", byte); }
    println!("");
}
fn scores(layers: &[Linear], x: &Tensor) {
    let y = forward(layers, x).unwrap();
    print!("{} {}", y.rows(), y.cols());
    for v in y.values() { print!(" {}", v.to_bits()); }
    println!("");
}
fn one() -> Tensor { Tensor::full(1, 1, 1.0).unwrap() }
fn roundtrip(layers: &[Linear]) -> Vec<Linear> {
    let encoded = to_bytes(layers);
    let loaded = from_bytes(&encoded, layers.len()).unwrap();
    assert!(to_bytes(&loaded) == encoded);
    loaded
}
fn codec() {
    let unusual = Linear::new(
        Tensor::cpu(&[-0.0, f64::from_bits(1)], 2, 1).unwrap(),
        Tensor::full(1, 1, -0.0).unwrap(),
    ).unwrap();
    let layers = [unusual, Linear::zeros(1, 3).unwrap()];
    let mut encoded = to_bytes(&roundtrip(&layers));
    for i in 0..encoded.len() {
        assert!(from_bytes(&encoded[..i], 2).is_none());
    }
    for depth in [0, 1, 3, 65] {
        assert!(from_bytes(&encoded, depth).is_none());
    }
    encoded.push(0);
    assert!(from_bytes(&encoded, 2).is_none());
    for i in [0, 8, 9, 34, 42, 43] {
        let mut bad = to_bytes(&layers);
        bad[i] = 255;
        assert!(from_bytes(&bad, 2).is_none());
    }
    for value in [0x7ff8000000000000, 0x7ff0000000000000, 0x4c80000000000000] {
        let mut bad = to_bytes(&layers);
        bad[10..18].copy_from_slice(&f64::from_bits(value).to_le_bytes());
        assert!(from_bytes(&bad, 2).is_none());
    }
    let mut maximum = Vec::new();
    for _ in 0..64 { maximum.push(Linear::zeros(64, 64).unwrap()); }
    assert!(roundtrip(&maximum).len() == 64);
}
fn main() {
    codec();
    let unit = one();
    let wide = Tensor::full(1, 2, 1.0).unwrap();
    let layers = [Linear::zeros(1, 1).unwrap()];
    let broken = [Linear::zeros(1, 2).unwrap(), Linear::zeros(1, 1).unwrap()];
    let saved = to_bytes(&layers);
    assert!(forward(&[], &unit).is_none());
    assert!(step(&[], &unit, &unit, 0.0).is_none());
    assert!(fit(&layers, &[]).is_none());
    assert!(!check_transition(&layers, &[], &saved));
    assert!(forward(&broken, &unit).is_none());
    assert!(step(&broken, &unit, &unit, 0.0).is_none());
    assert!(step(&layers, &wide, &unit, 0.0).is_none());
    assert!(step(&layers, &unit, &wide, 0.0).is_none());
    assert!(step(&layers, &unit, &unit, -1.0).is_none());
    assert!(step(&layers, &unit, &unit, f64::from_bits(0x7ff8000000000000)).is_none());
    assert!(step(&layers, &unit, &unit, 3.273390607896142e150).is_none());
    let invalid = [Batch::new(one(), one(), 0.25), Batch::new(one(), wide, 0.125)];
    assert!(fit(&layers, &invalid).is_none());
    assert!(!check_transition(&layers, &invalid, &saved));
    assert!(to_bytes(&layers) == saved);
    let mut deep = Vec::new();
    for _ in 0..64 { deep.push(Linear::new(one(), Tensor::full(1, 1, 0.0).unwrap()).unwrap()); }
    assert!(forward(&deep, &unit).unwrap().values()[0] == 1.0);
    assert!(step(&deep, &unit, &unit, 0.125).unwrap().len() == 64);
    deep.push(Linear::zeros(1, 1).unwrap());
    assert!(forward(&deep, &unit).is_none());
    assert!(step(&deep, &unit, &unit, 0.0).is_none());
"""

CASE = r"""
    scores(&layers, &x);
    let single = step(&layers, &x, &y, rate).unwrap();
    model(&single);
    let loaded = roundtrip(&single);
    let resumed = fit(&loaded, &batches[1..]).unwrap();
    let trained = fit(&layers, &batches).unwrap();
    let claim = to_bytes(&roundtrip(&trained));
    assert!(claim == to_bytes(&resumed));
    assert!(check_transition(&layers, &batches, &claim));
    assert!(!check_transition(&layers, &batches, &claim[1..]));
    model(&trained);
    scores(&trained, &x);
    model(&layers);
"""


def predict(layers, rows, x):
    """Store each layer's inputs and its activation before applying ReLU."""
    trace = []
    for k, n, weights, bias in layers:
        z = forward(rows, k, n, x, weights, bias)
        trace.append((x, z))
        x = [max(0.0, v) for v in z]
    return trace


def update(layers, batch):
    rows, x, y, rate = batch
    trace = predict(layers, rows, x)
    grad = [2 * (a - b) for a, b in zip(trace[-1][1], y, strict=True)]
    result = []
    for i in reversed(range(len(layers))):
        k, n, weights, bias = layers[i]
        inputs = trace[i][0]
        dx, dw, db = pullback(rows, k, n, inputs, weights, grad)
        w = [p - rate * g for p, g in zip(weights, dw, strict=True)]
        b = [p - rate * g for p, g in zip(bias, db, strict=True)]
        result.append((k, n, w, b))
        if i:
            grad = [g if z > 0 else 0.0 for g, z in zip(dx, trace[i - 1][1], strict=True)]
    return list(reversed(result))


def pack(xs):
    return struct.pack(f"<{len(xs)}d", *xs)


def payload(layers):
    return b"".join(
        struct.pack("<8sBB", b"BOROSLN1", k, n) + pack(w) + pack(b)
        for k, n, w, b in layers
    )


def packet(layers, batches, result):
    k, n = layers[0][0], layers[-1][1]
    header = struct.pack("<4sBBH", b"SEQ1", len(layers), 0, len(batches))
    body = b"".join(
        struct.pack("<BBBBd", m, k, n, 0, rate) + pack(x) + pack(y)
        for m, x, y, rate in batches
    )
    return header + payload(layers) + body + payload(result)


def tensor(rows, cols, values):
    data = ",".join(f"f64::from_bits({bits(x)})" for x in values)
    return f"Tensor::cpu(&[{data}], {rows}, {cols}).unwrap()"


def generate():
    rng = random.Random(1777)

    def values(size):
        return [rng.uniform(-1.0, 1.0) for _ in range(size)]

    code, expected, requests = [PRELUDE], [], []
    for widths in ((2, 3), (0, 2, 1), (4, 3, 5, 2), (7, 3, 2, 5, 4, 1)):
        k, n = widths[0], widths[-1]
        layers = [(a, b, values(a * b), values(b)) for a, b in zip(widths, widths[1:])]
        batches = [(m, values(m * k), values(m * n), 0.0625 / (m + 1)) for m in (3, 0, 4, 1)]
        code.append("let layers = [")
        for a, b, w, bias in layers:
            code.append(f"Linear::new({tensor(a, b, w)}, {tensor(1, b, bias)}).unwrap(),")
        code.append("]; let batches = [")
        for m, x, y, rate in batches:
            code.append(f"Batch::new({tensor(m, k, x)}, {tensor(m, n, y)}, f64::from_bits({bits(rate)})),")
        m, x, y, rate = batches[0]
        code += [
            "];",
            f"let x = {tensor(m, k, x)};",
            f"let y = {tensor(m, n, y)};",
            f"let rate = f64::from_bits({bits(rate)});",
            CASE,
        ]
        trained = layers
        for item in batches:
            trained = update(trained, item)
        expected.extend([
            [m, n, *map(bits, predict(layers, m, x)[-1][1])],
            list(payload(update(layers, batches[0]))),
            list(payload(trained)),
            [m, n, *map(bits, predict(trained, m, x)[-1][1])],
            list(payload(layers)),
        ])
        requests.append((packet(layers, batches, trained), 0))
        requests.append((packet(layers, list(reversed(batches)), trained), 1))
    code.append("}")
    return "\n".join(code), expected, requests


def differential(repo, tmp, code, expected):
    src = tmp / "main.rt"
    src.write_text(code)
    for mode in ("baseline", "optimized"):
        binary = tmp / mode
        build(repo, binary, "stack_check", src, mode=mode, typed=True)
        output = subprocess.check_output([binary], text=True, timeout=30)
        actual = [list(map(int, line.split())) for line in output.splitlines()]
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            if a != b:
                raise AssertionError((mode, i, a, b))
        print(f"{mode}: scores, reloaded layers and resumed bytes match at depths 1, 2, 3 and 5")


def replay_cases(requests):
    unit = [(1, 1, [1.0], [-0.0])]
    unchanged = [(1, [1.0], [1.0], 0.125)]
    for n in (64, 65):
        requests.append((packet(unit * n, unchanged, unit * n), int(n > 64)))
    for n in (8192, 8193):
        requests.append((packet(unit, unchanged * n, unit), int(n > 8192)))
    square = [(64, 64, [0.0] * 4096, [0.0] * 64)]
    requests.append((packet(square, [(64, [1.0] * 4096, [0.0] * 4096, 0.25)], square), 0))
    small = packet(unit, unchanged, unit)
    requests.append((small, 0))
    requests.extend((small[:i], 1) for i in range(len(small)))
    requests.append((small + b"!", 1))
    # Magic, counts, layer shape, batch shape, reserved bytes, and the sign of zero.
    for i in (0, 4, 5, 6, 8, 16, 17, 34, 35, 36, 37, len(small) - 1):
        changed = bytearray(small)
        changed[i] ^= 128
        requests.append((bytes(changed), 1))
    for value in (-1.0, float("inf"), float("nan")):
        requests.append((small[:38] + pack([value]) + small[46:], 1))
    for i, value in ((18, float("nan")), (18, 2.0**201), (26, float("inf")), (46, float("nan"))):
        requests.append((small[:i] + pack([value]) + small[i + 8:], 1))
    return requests


def replay(binary, requests):
    for i, (data, expected) in enumerate(requests):
        result = subprocess.run([binary], input=data, timeout=30)
        if result.returncode != expected:
            raise AssertionError((i, len(data), result.returncode, expected))
    # On Linux a read from an open directory descriptor fails with EISDIR.
    directory = os.open(ROOT, os.O_RDONLY)
    try:
        if subprocess.run([binary], stdin=directory, timeout=30).returncode != 2:
            raise AssertionError("read error did not produce status 2")
    finally:
        os.close(directory)
    print(f"SEQ1 passed {len(requests)} requests plus a failed read")


def training(binary, requests):
    count = 0
    for data, status in requests:
        if status:
            continue
        end = 8
        for _ in range(data[4]):
            k, n = data[end + 8:end + 10]
            end += 10 + 8 * (k + 1) * n
        size = end - 8
        fit, expected = b"FIT1" + data[4:-size], data[-size:]
        output = subprocess.check_output([binary], input=fit, timeout=30)
        if output != expected:
            raise AssertionError((count, "wrong trained payload"))
        for bad in (data, fit + expected, fit[:-1], fit + b"!"):
            rejected = subprocess.run([binary], input=bad, capture_output=True, timeout=30)
            if rejected.returncode != 1 or rejected.stdout:
                raise AssertionError((count, "invalid request returned data"))
        count += 1
    # A failed write must never report success, even after a valid training run.
    with open("/dev/full", "wb") as sink:
        result = subprocess.run([binary], input=fit, stdout=sink, timeout=30)
    if result.returncode != 2:
        raise AssertionError("write error did not produce status 2")
    print(f"FIT1 passed {count} exact outputs, {4 * count} rejections and a failed write")


def digest_of(stream):
    stream.seek(0)
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stream.seek(0)
    return digest


def digits(binary, trainer, demo):
    recipe = ROOT / "examples" / "sequential_fit" / "digits.py"
    with tempfile.TemporaryFile() as stream:
        if trainer:
            subprocess.run(
                [sys.executable, "-B", recipe, "--train", demo / "train.csv"],
                stdout=stream, timeout=60, check=True,
            )
            digest = digest_of(stream)
            if digest != "de7bd2210a9d91008841dcefd336807063cb6f0c389cd1926b000484ca505658":
                raise AssertionError(f"Optdigits training request changed: {digest}")
            trained = subprocess.check_output([trainer], stdin=stream, timeout=300)
            if trained != (demo / "digits.bin").read_bytes()[12:]:
                raise AssertionError("FIT1 output differs from the digit classifier")
            print("Optdigits training matched all 38,500 payload bytes after 7,200 updates")
            stream.seek(0)
            stream.truncate()
        subprocess.run(
            [sys.executable, "-B", recipe, demo / "train.csv", demo / "digits.bin"],
            stdout=stream, timeout=60, check=True,
        )
        digest = digest_of(stream)
        expected = "30c926171cec6827a01da7f962a01b27ff8a6a288dfd4984d1d72d2b8e0d130e"
        if digest != expected:
            raise AssertionError(f"Optdigits replay request changed: {digest}")
        subprocess.run([binary], stdin=stream, check=True, timeout=300)
        stream.seek(-8, os.SEEK_END)
        byte = stream.read(1)[0]
        stream.seek(-8, os.SEEK_END)
        stream.write(bytes([byte ^ 1]))
        stream.seek(0)
        if subprocess.run([binary], stdin=stream, timeout=300).returncode != 1:
            raise AssertionError("modified digit claim accepted or abnormal exit")
    print("Optdigits replay accepted 7,200 updates and rejected a one-bit change to the last bias")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    parser.add_argument("--train", type=Path, help="proof-enabled train_net executable")
    parser.add_argument("--replay", type=Path, help="proof-enabled verify_net executable")
    parser.add_argument("--digits", type=Path, help="optional examples/classify demo directory")
    args = parser.parse_args()
    if args.digits and not args.replay:
        parser.error("--digits requires --replay")
    code, expected, requests = generate()
    with tempfile.TemporaryDirectory(prefix="boros-sequential-") as tmp:
        differential(args.rattle_repo, Path(tmp), code, expected)
    requests = replay_cases(requests)
    trainer = args.train.resolve() if args.train else None
    if trainer:
        training(trainer, requests)
    if args.replay:
        replay(args.replay.resolve(), requests)
        if args.digits:
            digits(args.replay.resolve(), trainer, args.digits)


if __name__ == "__main__":
    main()
