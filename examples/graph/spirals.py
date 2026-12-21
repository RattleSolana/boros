#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fit a three-way spiral classifier with a shared layer and residual connection."""

import math
from pathlib import Path
import random
import sys

if __name__ == "__main__" and not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import boros as b
from boros import nn, optim
from boros.nn import functional as F


def spirals(n, seed):
    """Sample three noisy spirals from independent draws of angle and radius."""
    rng = random.Random(seed)
    points, labels = [], []
    for label in range(3):
        for _ in range(n):
            radius = rng.uniform(.07, 1.0)
            theta = 5 * radius + math.tau * label / 3 + rng.gauss(0, .18)
            points.append([radius * math.cos(theta), radius * math.sin(theta)])
            labels.append(label)
    return b.tensor(points), labels


class SpiralNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(2, 24)
        self.shared = nn.Linear(24, 24)
        self.head = nn.Linear(24, 3)

    def forward(self, x):
        h = self.project(x).tanh()
        z = self.shared(h).tanh()
        return self.head(h + self.shared(z).tanh())


def main():
    b.manual_seed(42)
    x, y = spirals(96, 1709)
    model = SpiralNet()
    optimizer = optim.AdamW(model.parameters(), lr=.022, weight_decay=.005)
    print(f"{sum(p.numel() for p in model.parameters())} trainable parameters")
    for i in range(120):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        if i in (0, 19, 59, 119):
            print(f"Step {i+1:3d}    training loss {loss.item():.6f}")

    test_x, test_y = spirals(200, 2891)
    with b.no_grad():
        scores = model.eval()(test_x)
        predictions = scores.argmax(dim=1).tolist()
    hits = sum(a == b_ for a, b_ in zip(predictions, test_y, strict=True))
    print(f"Held-out accuracy {hits}/{len(test_y)} ({hits/len(test_y):.2%})")
    if hits < 540:
        raise AssertionError("the spiral classifier did not converge")


if __name__ == "__main__":
    main()
