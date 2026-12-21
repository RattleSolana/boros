# SPDX-License-Identifier: Apache-2.0
"""Edit the network here. Run this file with --out NEW_DIR and, for real data, --csv FILE."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().with_name("boros.pyz")))

from boros import Sequential
from boros.project import rerun


def train(data, fit):
    # The last layer predicts one score per class or a single number.
    inputs = len(data.x[0])
    outputs = len(data.labels) or 1
    model = Sequential(inputs, 12, outputs, classifier=bool(data.labels))
    epochs = 20 if len(data.x) >= 320 else 80
    rate = (0.08 if data.labels else 0.025) / max(1, inputs/8)
    return fit(model, data.x, data.y, epochs=epochs, batch_size=32, lr=rate)


if __name__ == "__main__":
    rerun(__file__, train)
