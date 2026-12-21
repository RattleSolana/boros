#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train a small image CNN and resume it in the middle of a shuffled epoch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

if __name__ == "__main__" and not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import boros as b
from boros import nn, optim, runtime
from boros.utils.data import DataLoader, TensorDataset
from examples.classify.demo import ARCHIVE, dataset

BATCH = 64
EPOCHS = 12
SEED = 917
SHUFFLE = 234


def images(raw):
    rows = [list(map(int, line.split(b","))) for line in raw.splitlines()]
    pixels = b.tensor([[v / 16 for v in row[:-1]] for row in rows])
    digits = b.tensor([row[-1] for row in rows])
    return TensorDataset(pixels.reshape(-1, 1, 8, 8), digits)


def make_model():
    model = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Dropout(0.1), nn.Linear(16*4*4, 10),
    )
    return model, optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.005)


def train(model, optimizer, loader, *, start=0, stop, verbose=True):
    model.train()
    history = []
    epoch, offset = divmod(start, len(loader))
    for i in range(epoch, EPOCHS):
        optimizer.param_groups[0]["lr"] = 0.008 if i < 8 else 0.002
        for x, y in loader.iter_epoch(i, start_batch=offset):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            history.append(loss.item())
            if start + len(history) == stop:
                return history
        if verbose:
            print(f"Epoch {i+1:2d}    last batch loss {history[-1]:.6f}", flush=True)
        offset = 0
    return history


def evaluate(model, test):
    correct = 0
    scores = bytearray()
    with b.no_grad():
        model.eval()
        for x, y in DataLoader(test, batch_size=BATCH):
            logits = model(x)
            pred = logits.argmax(1).tolist()
            correct += sum(a == b for a, b in zip(pred, y.tolist(), strict=True))
            for row in logits.tolist():
                scores.extend(struct.pack("<10d", *row))
    return correct, bytes(scores)


def run(out, archive):
    files = dataset(archive)
    loader = DataLoader(images(files["train.csv"]), BATCH, shuffle=True, seed=SHUFFLE)
    b.manual_seed(SEED)
    model, opt = make_model()
    total = EPOCHS * len(loader)
    cursor = total // 2 + 17
    prefix = out / "prefix.safetensors"
    suffix = out / "full.safetensors"
    resumed = out / "resumed.safetensors"
    losses = train(model, opt, loader, stop=cursor)
    head = b.save_checkpoint(prefix, model, opt, metadata={"cursor": str(cursor)})
    losses += train(model, opt, loader, start=cursor, stop=total)
    final = b.save_checkpoint(suffix, model, opt, metadata={"cursor": str(total)})

    clone, other = make_model()
    meta = b.load_checkpoint(prefix, clone, other, expect=head)
    tail = train(clone, other, loader, start=int(meta["cursor"]), stop=total, verbose=False)
    b.save_checkpoint(resumed, clone, other, metadata={"cursor": str(total)})
    if len(losses) != total or losses[cursor:] != tail or suffix.read_bytes() != resumed.read_bytes():
        raise ValueError("resumed training diverged")
    print(f"All {len(tail)} resumed losses and {suffix.stat().st_size:,} checkpoint bytes match")

    test = images(files["test.csv"])
    correct, scores = evaluate(model, test)
    if (correct, scores) != evaluate(clone, test):
        raise ValueError("resumed test scores diverged")
    print(f"Test accuracy {correct}/{len(test)} ({correct/len(test):.2%})")
    return {
        "dataset": "UCI Optdigits, Alpaydin and Kaynak (1998), CC BY 4.0",
        "source": "https://doi.org/10.24432/C50P49", "archive_sha256": ARCHIVE,
        "graph_sha256": sha256(runtime.executable("graph").read_bytes()).hexdigest(),
        "train": len(loader.dataset), "test": len(test), "correct": correct,
        "batch_size": BATCH, "epochs": EPOCHS, "steps": total, "seed": SEED,
        "shuffle_seed": SHUFFLE, "cursor": cursor, "resumed_losses_equal": len(tail),
        "parameters": sum(p.numel() for p in model.parameters()),
        "first_loss": losses[0], "last_loss": losses[-1],
        "prefix_sha256": head, "checkpoint_sha256": final,
        "identical_checkpoint_bytes": suffix.stat().st_size,
        "test_scores_sha256": sha256(scores).hexdigest(), "identical_scores": len(scores)//8,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--archive", type=Path, help="optional pinned UCI Optdigits archive")
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    report = run(args.output, args.archive)
    (args.output / "evidence.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
