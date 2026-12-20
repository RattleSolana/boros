#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare dense binary64 parameters, optimizer slots and predictions to CPU autograd."""

from pathlib import Path
import random
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boros import Sequential, optim, wide
from boros.data import order


def check(torch, loss, optimizer, widths):
    categorical = loss == "cross_entropy"
    k, n = widths[0], widths[-1]
    seed = 61003
    rng = random.Random(seed)
    features = [[rng.uniform(-1, 1) for _ in range(k)] for _ in range(17)]
    labels = ([rng.randrange(n) for _ in features] if categorical else
              [[rng.uniform(-1, 1) for _ in range(n)] for _ in features])
    model = Sequential(*widths, classifier=categorical, loss=loss, optimizer=optimizer, seed=seed)
    x = torch.tensor(features, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.long if categorical else torch.float64)
    state = model.state_bytes
    params = []
    blocks = list(wide.layout(widths, optimizer.slots))

    def tensor(state, block):
        data = struct.unpack_from(f"<{block.rows*block.cols}d", state, block.start)
        return torch.tensor(data, dtype=torch.float64).reshape(block.rows, block.cols)

    for block in blocks:
        if not block.slot:
            params.append(torch.nn.Parameter(tensor(state, block)))

    def forward(batch):
        for i in range(0, len(params), 2):
            if i:
                batch = batch.relu()
            batch = torch.nn.functional.linear(batch, params[i].T, params[i+1][0])
        return batch

    if type(optimizer) is optim.SGD:
        rule = torch.optim.SGD(params, lr=optimizer.lr, momentum=optimizer.momentum, foreach=False)
        keys = ["momentum_buffer"]
    else:
        rule = getattr(torch.optim, type(optimizer).__name__)(
            params, lr=optimizer.lr, betas=optimizer.betas, eps=optimizer.eps,
            weight_decay=getattr(optimizer, "weight_decay", 0.0), foreach=False)
        keys = ["exp_avg", "exp_avg_sq"]

    peak = 0.0
    count = 0

    def compare(actual, expected):
        nonlocal peak, count
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        count += actual.numel()
        peak = max(peak, (actual - expected).abs().max().item())

    for epoch, batch_size in enumerate([6, 6, 4]):
        rate = optimizer.lr * (0.5 if epoch == 2 else 1.0)
        rule.param_groups[0]["lr"] = rate
        indices = order(len(x), epoch, 123)
        for i in range(0, len(x), batch_size):
            ids = indices[i:i+batch_size]
            rule.zero_grad(set_to_none=True)
            logits = forward(x[ids])
            if categorical:
                objective = torch.nn.functional.cross_entropy(logits, y[ids])
            elif loss == "mse":
                objective = torch.nn.functional.mse_loss(logits, y[ids])
            else:
                objective = (logits-y[ids]).square().sum()/len(ids)
            objective.backward()
            rule.step()
        model = model.fit(features, labels, batch_size=batch_size, lr=rate, shuffle_seed=123)
        with torch.no_grad():
            for block in blocks:
                p = params[2*(block.layer-1) + int(block.field == "bias")]
                expected = rule.state[p][keys[block.slot-1]] if block.slot else p
                compare(tensor(model.state_bytes, block), expected)
            prediction = forward(x)
            compare(torch.tensor(model.scores(features), dtype=torch.float64), prediction)
            if categorical:
                compare(torch.tensor(model.log_softmax(features), dtype=torch.float64),
                        prediction.log_softmax(dim=1))
                compare(torch.tensor(model.predict_proba(features), dtype=torch.float64),
                        prediction.softmax(dim=1))
    assert model.verify(features, labels)
    assert model.verify(features, labels, expanded=True)
    return count, peak


def main():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    peak = values = runs = 0
    for widths in [(7, 3), (73, 67, 19, 7)]:
        for loss in ["squared_error", "mse", "cross_entropy"]:
            for rule in [optim.SGD(.012), optim.SGD(.012, .85), optim.Adam(.002),
                         optim.AdamW(.002, betas=(.8, .97), weight_decay=.07)]:
                count, difference = check(torch, loss, rule, widths)
                runs += 1
                values += count
                peak = max(peak, difference)
    print(f"PyTorch {torch.__version__}, {runs} schedules, {values} values, max |error| {peak:.6g}")
    print("Boros replay and expanded replay matched every state byte for all schedules")


if __name__ == "__main__":
    main()
