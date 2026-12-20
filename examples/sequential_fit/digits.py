#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stream a FIT1 or SEQ1 request for the published 120-epoch Optdigits recipe."""

import argparse
import hashlib
from pathlib import Path
import struct
import sys

TRAIN_SHA256 = "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
EPOCHS = 120
ROWS = 3823
BATCH = 64
UPDATES = EPOCHS * ((ROWS + BATCH - 1) // BATCH)


def integers(seed):
    while True:
        seed = seed * 48271 % 2147483647
        yield seed


def initial():
    sequence = integers(12345)
    for inputs, outputs in ((64, 64), (64, 10)):
        yield struct.pack("<8sBB", b"BOROSLN1", inputs, outputs)
        for _ in range(inputs * outputs):
            yield struct.pack("<d", (next(sequence) - 2**30) / 2**33)
        yield bytes(8 * outputs)


def permutation(epoch):
    order = list(range(ROWS))
    shuffle = integers(1709 + epoch)
    for i in range(ROWS - 1, 0, -1):
        j = next(shuffle) % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def request(training, claimed, out):
    with training.open("rb") as stream:
        data = stream.read(1 << 20)
    if hashlib.sha256(data).hexdigest() != TRAIN_SHA256:
        raise ValueError("expected the official Optdigits training split")
    xs, ys = [], []
    for line in data.splitlines():
        *pixels, label = map(int, line.split(b","))
        xs.append(struct.pack("<64d", *(p / 16 for p in pixels)))
        ys.append(struct.pack("<10d", *(float(k == label) for k in range(10))))

    layers = b"".join(initial())
    claim = b""
    if claimed is not None:
        with claimed.open("rb") as stream:
            model = stream.read(12 + len(layers) + 1)
        if len(model) != 12 + len(layers) or model[:12] != struct.pack("<8sI", b"BOROSDG1", EPOCHS):
            raise ValueError("expected a 120-epoch BOROSDG1 checkpoint")
        claim = model[12:]

    magic = b"FIT1" if claimed is None else b"SEQ1"
    out.write(struct.pack("<4sBBH", magic, 2, 0, UPDATES))
    out.write(layers)
    for epoch in range(EPOCHS):
        order = permutation(epoch)
        for start in range(0, ROWS, BATCH):
            rows = order[start:start + BATCH]
            out.write(struct.pack("<BBBBd", len(rows), 64, 10, 0, 0.0625 / len(rows)))
            out.write(b"".join(xs[i] for i in rows))
            out.write(b"".join(ys[i] for i in rows))
    out.write(claim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path, help="official train.csv from examples/classify")
    parser.add_argument("--train", action="store_true", help="emit FIT1 with no claim")
    parser.add_argument("claimed", type=Path, nargs="?", help="candidate digits.bin from examples/classify")
    args = parser.parse_args()
    if args.train != (args.claimed is None):
        parser.error("provide --train alone or supply a candidate digits.bin")
    if sys.stdout.isatty():
        parser.error("redirect stdout to a file or pipe it into the matching executable")
    try:
        request(args.training, args.claimed, sys.stdout.buffer)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
