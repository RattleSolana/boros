# SPDX-License-Identifier: Apache-2.0
"""Recompute every prefix prediction in CPU PyTorch from the Boros checkpoint."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from boros.datasets import MNIST, mnist
from boros_run.records import require


def check(snapshot, evidence, dataset):
    require(sha256(snapshot.read_bytes()).hexdigest() == evidence["final_sha256"],
            "unexpected weights")
    require(evidence["datasets"] == MNIST, "unexpected dataset")
    net = torch.nn.Module()
    net.gru = torch.nn.GRU(28, 32, dtype=torch.float64)
    net.head = torch.nn.Linear(32, 10, dtype=torch.float64)
    state = {key.removeprefix("model."): value
             for key, value in load_file(snapshot).items() if key.startswith("model.")}
    net.load_state_dict(state, strict=True)
    net.eval()
    images, labels = map(np.asarray, dataset)
    require(len(labels) == evidence["test_images"], "wrong split")
    with torch.no_grad():
        for stop, result in zip((7, 14, 21, 28), evidence["prefixes"], strict=True):
            outputs = []
            for start in range(0, len(labels), 256):
                # Truncate the input before calling PyTorch. Even the GRU
                # cannot access future rows when making an early decision.
                data = images[start:start+256].reshape(-1, 28, 28)[:, :stop].copy()
                rows = torch.tensor(data, dtype=torch.float64).transpose(0, 1)/255
                _, h = net.gru(rows)
                outputs.append(net.head(h[0]).argmax(-1).numpy())
            predictions = np.concatenate(outputs).astype(np.uint8)
            count = int((predictions == labels).sum())
            require(result["rows"] == stop and count == result["correct"]
                    and sha256(predictions.tobytes()).hexdigest() == result["predictions_sha256"],
                    f"prediction mismatch after {stop} rows")
            print(f"PyTorch {torch.__version__} matched {len(labels):,} predictions after {stop} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    check(args.run/"model.safetensors", json.loads((args.run/"rows.json").read_bytes()),
          mnist(args.data, train=False))


if __name__ == "__main__":
    main()
