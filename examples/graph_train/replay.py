#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce a published checkpoint through closed graph training and exact replay."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys

if __name__ == "__main__" and not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import boros as b
from boros import nn, optim, runtime
from boros.utils.data import DataLoader
from examples.cnn import train as cnn
from examples.graph_train.one_bit import challenge
from examples.sequence import reverse as seq


def schedule(name, archive):
    if name == "cnn":
        data = cnn.dataset(archive)
        loader = DataLoader(cnn.images(data["train.csv"]), cnn.BATCH, shuffle=True, seed=cnn.SHUFFLE)
        b.manual_seed(cnn.SEED)
        model, opt = cnn.make_model()
        for epoch in range(cnn.EPOCHS):
            opt.lr = .008 if epoch < 8 else .002
            yield model, opt, loader.iter_epoch(epoch), None
    else:
        b.manual_seed(seq.SEED)
        model = seq.Reverse()
        opt = optim.AdamW(model.parameters(), lr=.004, betas=(.9, .98), weight_decay=.01)
        loader = DataLoader(seq.dataset(seq.sequences()[:seq.TRAIN]), seq.BATCH, shuffle=True, seed=94)
        for epoch in range(seq.EPOCHS):
            yield model, opt, loader.iter_epoch(epoch), 1.


def objective(name, model, x, y):
    logits = model(x)
    return nn.functional.cross_entropy(logits if name == "cnn" else logits.transpose(1, 2), y)


def reproduce(name, out, *, archive=None, keep=False):
    golden = json.loads((Path(__file__).resolve().parents[1]/name/"evidence.json").read_text())
    out.mkdir(mode=0o700)
    transcript = sha256()
    losses = sha256()
    steps = windows = total = 0
    for epoch, (model, opt, batches, limit) in enumerate(schedule(name, archive), 1):
        # Bound peak memory. Every window is independently replayed from its
        # initial state, including the previous window's optimizer slots.
        while chunk := list(islice(batches, 8)):
            graphs = (objective(name, model, x, y) for x, y in chunk)
            run = opt.run(graphs, max_grad_norm=limit)
            run.verify()
            if keep:
                run.save(out / f"{windows:04d}.bgraph")
            transcript.update(sha256(run.request).digest())
            transcript.update(sha256(run.result).digest())
            losses.update(run.result[:8*len(chunk)])
            total += len(run.request)
            windows += 1
            steps += len(chunk)
        print(f"Epoch {epoch:2d}    {steps} updates replayed    loss {run.losses[-1]:.6f}", flush=True)

    metadata = {"cursor": str(steps)} if name == "cnn" else {"epochs": str(seq.EPOCHS)}
    checkpoint = b.save_checkpoint(out/"model.safetensors", model, opt, metadata=metadata)
    if steps != golden["steps"] or checkpoint != golden["checkpoint_sha256"]:
        raise ValueError("closed training differs from the original training loop")

    # Also check a bit that only affects future optimization.
    edited = bytearray(run.result)
    edited[-8] ^= 1
    diff = run.difference(bytes(edited))
    if diff is None or diff.offset != len(edited)-8 or diff.field != "exp_avg_sq" or diff.xor != 1:
        raise ValueError("replay failed to locate the changed optimizer bit")
    print(f"Exact checkpoint match    {checkpoint}")
    print(f"Last window    {diff}")
    report = {
        "example": name, "steps": steps, "replayed_windows": windows,
        "request_bytes": total, "ordered_request_result_sha256": transcript.hexdigest(),
        "losses_sha256": losses.hexdigest(), "checkpoint_sha256": checkpoint,
        "graph_train_sha256": sha256(runtime.executable("graph_train").read_bytes()).hexdigest(),
        "final_window_edit": asdict(diff),
    }
    if name == "sequence":
        report["one_bit"] = challenge(out, model, opt, run)
    (out/"evidence.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", choices=("cnn", "sequence"))
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--archive", type=Path, help="optional UCI Optdigits archive for cnn")
    parser.add_argument("--keep", action="store_true", help="save each private trace, including inputs")
    args = parser.parse_args()
    reproduce(args.example, args.output, archive=args.archive, keep=args.keep)
