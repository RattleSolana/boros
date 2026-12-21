# SPDX-License-Identifier: Apache-2.0
"""Recognize MNIST digits as rows arrive, with replay and exact GRU continuation."""

import argparse
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import random
import struct

import numpy as np

import boros as b
from boros import nn, optim
from boros.datasets import MNIST, mnist
from boros.nn import functional as F
from boros_run.records import require, unique_write

BATCH = 128
WINDOW = 4
EPOCHS = 3
CUTOFFS = (7, 14, 21, 28)
SEED = 71


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(28, 32)
        self.head = nn.Linear(32, 10)

    def forward(self, rows):
        sequence, _ = self.gru(rows)
        # Unidirectional. The state at a cutoff sees only its prefix.
        return self.head(sequence[6::7])


def batches(dataset, *, epoch=None):
    images, labels = map(np.asarray, dataset)
    order = list(range(len(labels)))
    if epoch is not None:
        random.Random(1000+epoch).shuffle(order)
    for start in range(0, len(labels), BATCH):
        ids = order[start:start+BATCH]
        rows = images[ids].reshape(-1, 28, 28).transpose(1, 0, 2)
        yield b.from_numpy(rows.astype(np.float64)/255), labels[ids]


def objectives(model, group):
    for images, labels in group:
        scores = model(images).reshape(-1, 10)
        target = b.from_numpy(np.tile(labels, len(CUTOFFS)))
        yield F.cross_entropy(scores, target)


def train(out, dataset):
    b.manual_seed(SEED)
    model = Reader()
    optimizer = optim.AdamW(model.parameters(), lr=.006)
    trace_digest = sha256()
    losses, windows, epochs = [], [], []
    resume = resumed = copy = None
    boundary = 0
    for epoch in range(EPOCHS):
        stream = batches(dataset, epoch=epoch)
        total, seen = 0., 0
        while group := list(islice(stream, WINDOW)):
            trace = optimizer.run(objectives(model, group))
            # Before the snapshot, replay the request directly. Afterward,
            # independently bind and verify each window on a second model.
            if resumed is None:
                trace.verify(request_sha256=trace.request_sha256)
            else:
                resumed.run(objectives(copy, group), verify=trace)
            trace_digest.update(bytes.fromhex(trace.request_sha256))
            trace_digest.update(sha256(trace.result).digest())
            windows.append(len(trace.request))
            for value, (_, labels) in zip(trace.losses, group, strict=True):
                losses.append(value)
                total += value*len(labels)
                seen += len(labels)
        require(seen == len(dataset[1]), "missing training example")
        epochs.append(total/seen)
        print(f"Epoch {epoch+1}    {len(losses):4d} updates replayed    loss {epochs[-1]:.6f}", flush=True)
        if epoch == 0:
            path = out/"resume.safetensors"
            resume = b.save_checkpoint(path, model, optimizer, metadata={"epoch": "1"})
            copy = Reader()
            resumed = optim.AdamW(copy.parameters())
            meta = b.load_checkpoint(path, copy, resumed, expect=resume)
            require(meta == {"epoch": "1"}, "wrong resume position")
            boundary = len(losses)
    final = b.save_checkpoint(out/"model.safetensors", model, optimizer)
    continued = b.save_checkpoint(out/"continued.safetensors", copy, resumed)
    require(final == continued, "resumed checkpoint differs")
    head = trace.save(out/"last.bgraph")
    require(b.GraphRun.load(out/"last.bgraph", expect=head) == trace, "saved replay differs")
    return model, {
        "seed": SEED, "batch": BATCH, "epoch_mean_loss": epochs, "updates": len(losses),
        "windows": len(windows), "total_request_bytes": sum(windows),
        "replayed_after_restart": len(losses)-boundary, "resume_sha256": resume,
        "final_sha256": final, "continued_sha256": continued, "last_trace_sha256": head,
        "all_windows_sha256": trace_digest.hexdigest(),
        "losses_sha256": sha256(struct.pack(f"<{len(losses)}d", *losses)).hexdigest(),
    }


def evaluate(out, model, dataset):
    model.eval()
    groups = []
    with b.session(), b.no_grad():
        for images, _ in batches(dataset):
            groups.append(model(images).argmax(-1).numpy().astype(np.uint8))
    predictions = np.concatenate(groups, axis=1)
    labels = np.asarray(dataset[1])
    require(predictions.shape == (len(CUTOFFS), len(labels)), "missing prediction")
    unique_write(out/"predictions.u8", predictions.tobytes())
    results = []
    for stop, values in zip(CUTOFFS, predictions, strict=True):
        count = int((values == labels).sum())
        print(f"{stop:2d} rows    {count}/{len(labels)} correct")
        results.append({"rows": stop, "correct": count,
                        "predictions_sha256": sha256(values.tobytes()).hexdigest()})
    return {"test_images": len(labels), "prefixes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new private directory")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    training = mnist(args.data, download=args.download)
    test = mnist(args.data, train=False, download=args.download)
    args.out.mkdir(mode=0o700)
    model, record = train(args.out, training)
    record.update(evaluate(args.out, model, test))
    record["datasets"] = MNIST
    unique_write(args.out/"rows.json", (json.dumps(record, indent=2, sort_keys=True,
                                                   allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
