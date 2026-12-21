#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare CPU recurrent cells, sequence states, pullbacks and AdamW updates."""

import torch
from graph_torch import Compare, b


def tensors(value):
    if isinstance(value, tuple):
        for item in value:
            yield from tensors(item)
    else:
        yield value


def check_gradients(compare, model, reference, inputs, case):
    for name, parameter in model.named_parameters():
        compare(parameter.grad, reference.get_parameter(name).grad, (case, name, "gradient"))
    for label, actual, expected in inputs:
        compare(actual.grad, expected.grad, (case, label, "gradient"))


def case(compare, name, *, single=False, initial=True, steps=4, batch=2, evaluate=False,
         **kwargs):
    cell = name.endswith("Cell")
    ref = getattr(torch.nn, name)(3, 5, **kwargs)
    actual = getattr(b.nn, name)(3, 5, **kwargs)
    assert tuple(actual.state_dict()) == tuple(ref.state_dict())
    actual.load_state_dict({k: v.detach().tolist() for k, v in ref.state_dict().items()})
    if evaluate:
        ref.eval()
        actual.eval()
    inputs = []

    def pair(label, shape):
        t = torch.randn(shape, requires_grad=True)
        x = b.tensor(t.detach().tolist(), requires_grad=True)
        inputs.append((label, x, t))
        return x, t

    leading = () if single else (batch,)
    if cell:
        input_shape = leading + (3,)
        state_shape = leading
    else:
        positions = (steps,) + leading
        if kwargs.get("batch_first"):
            positions = positions[::-1]
        input_shape = positions + (3,)
        groups = kwargs.get("num_layers", 1)*(2 if kwargs.get("bidirectional") else 1)
        state_shape = (groups,) + leading
    x, xt = pair("input", input_shape)
    hx = ht = None
    if initial:
        hx, ht = pair("hidden", state_shape + (kwargs.get("proj_size") or 5,))
        if name.startswith("LSTM"):
            cx, ct = pair("cell", state_shape + (5,))
            hx, ht = (hx, cx), (ht, ct)
    result = list(tensors(actual(x, hx)))
    target = list(tensors(ref(xt, ht)))
    label = (name, input_shape, initial, kwargs)
    # Independent cotangents expose ordering mistakes and contributions from
    # both the final states and the full output sequence.
    objectives = []
    seeds = []
    for i, (value, expected) in enumerate(zip(result, target, strict=True)):
        compare(value, expected, (label, i))
        seed = torch.randn_like(expected)
        objectives.append((value * b.tensor(seed.tolist())).sum())
        seeds.append(seed)
    torch.autograd.backward(target, seeds)
    sum(objectives).backward()
    check_gradients(compare, actual, ref, inputs, label)


def configurations(compare):
    count = 0
    for kind in ("RNN", "GRU", "LSTM"):
        for opts in ({}, {"single": True, "initial": False},
                     {"batch": 1, "bias": False}, {"single": True, "bias": False}):
            case(compare, kind+"Cell", **opts)
            count += 1
        for opts in (
            {}, {"initial": False, "batch_first": True, "steps": 1, "batch": 1},
            {"num_layers": 2, "single": True, "bidirectional": True, "batch_first": True},
            {"num_layers": 2, "bias": False, "bidirectional": True, "batch_first": True},
            {"num_layers": 3, "bidirectional": True, "dropout": .4, "evaluate": True},
            {"num_layers": 2, "dropout": 1., "batch_first": True},
            {"single": True, "initial": False, "bias": False},
        ):
            case(compare, kind, **opts)
            count += 1
    for name, opts in (
        # More than 4,096 input rows exercises the tiled input projection.
        ("RNN", {"steps": 3, "batch": 1366}),
        ("RNNCell", {"nonlinearity": "relu", "single": True}),
        ("RNN", {"nonlinearity": "relu", "num_layers": 2, "bidirectional": True}),
        ("LSTM", {"proj_size": 2, "num_layers": 2, "bidirectional": True, "batch_first": True}),
        ("LSTM", {"proj_size": 1, "num_layers": 2, "bidirectional": True, "single": True,
                  "bias": False}),
        ("LSTM", {"proj_size": 4, "batch_first": True, "initial": False}),
    ):
        case(compare, name, **opts)
        count += 1
    return count


def train(compare, name, **options):
    net = getattr(b.nn, name)(3, 5, batch_first=True, **options)
    ref = getattr(torch.nn, name)(3, 5, batch_first=True, **options)
    ref.load_state_dict({k: torch.tensor(v.tolist()) for k, v in net.state_dict().items()})
    config = {"lr": .007, "weight_decay": .03, "betas": (.8, .97)}
    opt = b.optim.AdamW(net.parameters(), **config)
    rule = torch.optim.AdamW(ref.parameters(), **config, foreach=False)
    for i, length in enumerate((4, 1, 5, 3)):
        opt.zero_grad()
        rule.zero_grad()
        xt = torch.randn(3, length, 3, requires_grad=True)
        x = b.tensor(xt.detach().tolist(), requires_grad=True)
        y, _ = net(x)
        expected, _ = ref(xt)
        goal = torch.randn_like(expected)
        loss = b.nn.functional.mse_loss(y, goal.tolist())
        target = torch.nn.functional.mse_loss(expected, goal)
        loss.backward()
        target.backward()
        compare(loss, target, (name, i, "loss"))
        check_gradients(compare, net, ref, [("input", x, xt)], (name, i))
        opt.step()
        rule.step()
        state = opt.state
        for key, p in net.named_parameters():
            q = ref.get_parameter(key)
            compare(p, q, (name, i, key))
            for slot in ("exp_avg", "exp_avg_sq"):
                compare(state[p][slot], rule.state[q][slot], (name, i, key, slot))
    return 4


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(831)
    b.manual_seed(918)
    compare = Compare()
    cases = configurations(compare)
    updates = train(compare, "RNN", num_layers=2)
    updates += train(compare, "GRU", bidirectional=True)
    updates += train(compare, "LSTM", num_layers=2, proj_size=3, bidirectional=True)
    print(f"PyTorch {torch.__version__}, {cases} recurrent cases, {updates} AdamW steps, "
          f"{compare.values:,} values, max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
