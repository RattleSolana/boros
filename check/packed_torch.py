#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare packed CPU recurrence, states and all pullbacks with PyTorch."""

import torch
from torch.nn.utils import rnn as reference
from graph_torch import Compare, b
from recurrent_torch import check_gradients, tensors

rnn = b.nn.utils.rnn


def case(compare, kind, lengths=(2, 5, 1, 2, 4), *, sorted_input=False, initial=True,
         separate=False, evaluate=False, **options):
    label = (kind, lengths, sorted_input, initial, separate, options)
    model = getattr(b.nn, kind)(3, 5, **options)
    ref = getattr(torch.nn, kind)(3, 5, **options)
    if separate:
        ref.load_state_dict({k: torch.tensor(v.tolist()) for k, v in model.state_dict().items()})
    else:
        model.load_state_dict({k: v.detach().tolist() for k, v in ref.state_dict().items()})
    if evaluate:
        model.eval()
        ref.eval()
    leaves = []

    def pair(name, shape):
        xt = torch.randn(shape, requires_grad=True)
        x = b.tensor(xt.detach().tolist(), requires_grad=True)
        leaves.append((name, x, xt))
        return x, xt

    first = options.get("batch_first", False)
    batch = len(lengths)
    if separate:
        xs, ts = zip(*(pair(i, (n, 3)) for i, n in enumerate(lengths)), strict=True)
        packed = rnn.pack_sequence(xs, enforce_sorted=sorted_input)
        expected = reference.pack_sequence(ts, enforce_sorted=sorted_input)
    else:
        length = max(lengths)+2
        shape = (batch, length, 3) if first else (length, batch, 3)
        x, xt = pair("input", shape)
        packed = rnn.pack_padded_sequence(x, b.tensor(lengths), first, sorted_input)
        expected = reference.pack_padded_sequence(xt, lengths, first, sorted_input)
    packed.data.retain_grad()
    expected.data.retain_grad()
    leaves.append(("packed input", packed.data, expected.data))
    hx = hxt = None
    if initial:
        groups = options.get("num_layers", 1)*(2 if options.get("bidirectional") else 1)
        hx, hxt = pair("hidden", (groups, batch, options.get("proj_size") or 5))
        if kind == "LSTM":
            c, ct = pair("cell", (groups, batch, 5))
            hx, hxt = (hx, c), (hxt, ct)

    output, state = model(packed, hx)
    target, h = ref(expected, hxt)
    compare(packed.data, expected.data, (label, "input rows"))
    for field in ("batch_sizes", "sorted_indices", "unsorted_indices"):
        compare(getattr(output, field), getattr(target, field), (label, field), tol=0.)
    args = (not first, -2.75, max(lengths)+3)
    padded, actual_lengths = rnn.pad_packed_sequence(output, *args)
    yt, target_lengths = reference.pad_packed_sequence(target, *args)
    compare(actual_lengths, target_lengths, (label, "lengths"), tol=0.)

    # Independent seeds on rows, padded output and every state detect both
    # dropped and double-counted edges, including gradients from the padding.
    values = [output.data, padded, *tensors(state)]
    targets = [target.data, yt, *tensors(h)]
    losses, seeds = [], []
    for i, (value, t) in enumerate(zip(values, targets, strict=True)):
        compare(value, t, (label, i))
        seed = torch.randn_like(t)
        losses.append((value*b.tensor(seed.tolist())).sum())
        seeds.append(seed)
    torch.autograd.backward(targets, seeds)
    sum(losses).backward()
    check_gradients(compare, model, ref, leaves, label)


def padding(compare):
    for first in (True, False):
        for side in ("left", "right"):
            ts = [torch.randn(n, 2, 3, requires_grad=True) for n in (1, 4, 2)]
            xs = [b.tensor(t.detach().tolist(), requires_grad=True) for t in ts]
            output = rnn.pad_sequence(xs, first, -1.5, side)
            target = reference.pad_sequence(ts, first, -1.5, side)
            compare(output, target, (first, side), tol=0.)
            seed = torch.randn_like(target)
            output.backward(b.tensor(seed.tolist()))
            target.backward(seed)
            for x, t in zip(xs, ts, strict=True):
                compare(x.grad, t.grad, (first, side, "gradient"), tol=0.)


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(184)
    b.manual_seed(318)
    compare = Compare()
    cases = 0
    with b.session():
        for name in ("RNN", "GRU", "LSTM"):
            case(compare, name)
            case(compare, name, (4, 3, 3, 1), sorted_input=True, initial=False, batch_first=True)
            case(compare, name, (1,), num_layers=2, bidirectional=True)
            case(compare, name, (3, 3, 3), separate=True, bias=False, bidirectional=True)
            case(compare, name, num_layers=2, bidirectional=True, batch_first=True)
            case(compare, name, num_layers=3, bidirectional=True, bias=False, dropout=.4,
                 evaluate=True, separate=True)
            case(compare, name, num_layers=2, dropout=1., batch_first=True, initial=False)
            cases += 7
        case(compare, "RNN", nonlinearity="relu", num_layers=2, bidirectional=True)
        case(compare, "LSTM", proj_size=2, num_layers=2, bidirectional=True, batch_first=True)
        case(compare, "LSTM", proj_size=1, num_layers=2, bias=False, separate=True)
        case(compare, "LSTM", (4, 4, 2, 1), sorted_input=True, initial=False, proj_size=3,
             num_layers=2, bidirectional=True)
        cases += 4
        padding(compare)
    print(f"PyTorch {torch.__version__}, {cases} packed cases, 4 padding cases, {compare.values:,} values, "
          f"max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
