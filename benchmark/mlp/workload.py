# SPDX-License-Identifier: Apache-2.0
"""Identical little-endian input batches, initial layers and timing order."""

import math
import random
import struct

CASES = {"small": (64, 32, 32, 8), "medium": (128, 128, 128, 32)}
SEED = 1709
STEPS = 16
RATE = .05
HEADER = struct.Struct("<4s5Hd")
METHODS = ("boros_step", "boros_session", "boros_run", "boros_repeat",
           "torch", "candle", "replay_run", "replay_repeat")


def layout(shape):
    rows, inputs, hidden, outputs = shape
    return ((rows, inputs), (rows, outputs), (hidden, inputs), (hidden,),
            (outputs, hidden), (outputs,))


def fixture(shape):
    """Inputs and targets in [-1, 1], weights and biases in ±1/sqrt(fan-in)."""
    rng = random.Random(SEED)
    _, inputs, hidden, _ = shape
    data = bytearray(HEADER.pack(b"MLP1", *shape, STEPS, RATE))
    for dims, fan in zip(layout(shape), (1, 1, inputs, inputs, hidden, hidden), strict=True):
        width = 1 / math.sqrt(fan)
        count = math.prod(dims)
        data.extend(struct.pack(f"<{count}d", *(rng.uniform(-width, width) for _ in range(count))))
    return bytes(data)


def orders(names=METHODS):
    """Balance position and immediate predecessor in a full Williams design."""
    n = len(names)
    offsets = [0] + [(i+1)//2 if i % 2 else -(i//2) for i in range(1, n)]
    rows = [[names[(i+j) % n] for j in offsets] for i in range(n)]
    return rows + [row[::-1] for row in rows] if n % 2 else rows
