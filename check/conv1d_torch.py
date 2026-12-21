#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare signal operators, gradients, AdamW updates and weight exchange on CPU."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import torch
from graph_torch import Compare, b
from layout_torch import check


def filters(compare, cases):
    x = torch.randn(3, 4, 17)
    for groups, outputs in ((1, 5), (2, 6), (4, 8)):
        w = torch.randn(outputs, 4//groups, 4)
        bias = torch.randn(outputs)
        check(compare, cases, ("stride", groups), [x, w, bias],
              lambda t, v, k, a, g=groups: t.nn.functional.conv1d(v, k, a, (2,), (3,), (2,), g))
        check(compare, cases, ("same", groups), [x[0], w],
              lambda t, v, k, g=groups: t.nn.functional.conv1d(v, k, padding="same", groups=g))
    check(compare, cases, "valid", [x, torch.randn(3, 4, 1)],
          lambda t, v, k: t.nn.functional.conv1d(v, k, padding="valid"))
    check(compare, cases, "tiled", [torch.randn(3, 2, 1367), torch.randn(3, 2, 3)],
          lambda t, v, k: t.nn.functional.conv1d(v, k, padding=1))

    for mode in ("zeros", "reflect", "replicate", "circular"):
        for data, options in (
            (x[0], {"kernel_size": 4, "padding": "same", "bias": False, "groups": 2}),
            (x, {"kernel_size": (3,), "stride": 2, "padding": 2, "dilation": (2,), "groups": 4}),
        ):
            net = b.nn.Conv1d(4, 8, padding_mode=mode, **options)
            ref = torch.nn.Conv1d(4, 8, padding_mode=mode, **options)
            assert tuple(net.state_dict()) == tuple(ref.state_dict())
            net.load_state_dict({k: v.tolist() for k, v in ref.state_dict().items()})
            check(compare, cases, (mode, data.shape), [data], lambda _, v, m=net: m(v),
                  lambda _, v, m=ref: m(v))
            for name, p in net.named_parameters():
                compare(p.grad, ref.get_parameter(name).grad, (mode, name))


def pooling(compare, cases):
    x = torch.randn(3, 2, 14)
    tied = -torch.randint(1, 4, (2, 3, 13)).double()
    for ceil in (False, True):
        for data in (x, x[0], tied):
            def maximum(t, v, c=ceil):
                return t.nn.functional.max_pool1d(v, (3,), 2, 1, 2, c, True)

            check(compare, cases, ("maximum", ceil), [data],
                  lambda t, v, f=maximum: f(t, v)[0])
            compare(maximum(b, b.tensor(data.tolist()))[1], maximum(torch, data)[1],
                    ("indices", ceil), tol=0.)
            for include in (False, True):
                check(compare, cases, ("average", ceil, include), [data],
                      lambda t, v, c=ceil, p=include: t.nn.functional.avg_pool1d(v, 3, 2, 1, c, p))
    for data in (x, x[0]):
        for size in (1, 5, (7,), 19):
            check(compare, cases, ("adaptive", size), [data],
                  lambda t, v, n=size: t.nn.functional.adaptive_avg_pool1d(v, n))
        check(compare, cases, "default stride", [data],
              lambda t, v: t.nn.MaxPool1d(2)(t.nn.AvgPool1d(2)(v)))
    check(compare, cases, "tiled max", [torch.randn(2, 3, 1399)],
          lambda t, v: t.nn.MaxPool1d(3, 2, 1)(v))


def classifier(nn):
    return nn.Sequential(
        nn.Conv1d(2, 4, 3, padding=2, dilation=2, groups=2, bias=False, padding_mode="replicate"),
        nn.Tanh(), nn.MaxPool1d(3, stride=2, padding=1, ceil_mode=True),
        nn.Conv1d(4, 6, 3, padding="same", groups=2), nn.SiLU(),
        nn.AvgPool1d(3, 2, 1, count_include_pad=False), nn.AdaptiveAvgPool1d(3),
        nn.Flatten(), nn.Linear(18, 3),
    )


def train(compare, root):
    model, ref = classifier(b.nn), classifier(torch.nn)
    bridge = find_spec("safetensors") is not None
    if bridge:
        from safetensors.torch import load_file, save_file
        save_file(ref.state_dict(), root/"input.safetensors")
        b.safetensors.load_model(model, root/"input.safetensors")
    else:
        model.load_state_dict({k: v.tolist() for k, v in ref.state_dict().items()})
    assert tuple(model.state_dict()) == tuple(ref.state_dict())
    for key, value in model.state_dict().items():
        compare(value, ref.state_dict()[key], ("input weight", key), tol=0.)

    rule = torch.optim.AdamW(ref.parameters(), lr=.003, foreach=False)
    opt = b.optim.AdamW(model.parameters(), lr=.003)
    lengths = (17, 21, 16, 18, 23, 20)
    for i, length in enumerate(lengths):
        x = torch.randn(3, 2, length, requires_grad=True)
        labels = torch.randint(0, 3, (3,))
        bx = b.tensor(x.detach().tolist(), requires_grad=True)
        opt.zero_grad()
        rule.zero_grad()
        z, bz = ref(x), model(bx)
        loss = torch.nn.functional.cross_entropy(z, labels)
        actual = b.nn.functional.cross_entropy(bz, labels.tolist())
        loss.backward()
        actual.backward()
        compare(bz, z, (i, "logits"))
        compare(actual, loss, (i, "loss"))
        compare(bx.grad, x.grad, (i, "input gradient"))
        opt.step()
        rule.step()
        state = opt.state
        for key, p in model.named_parameters():
            q = ref.get_parameter(key)
            compare(p.grad, q.grad, (i, key, "gradient"))
            compare(p, q, (i, key, "parameter"))
            for slot in ("exp_avg", "exp_avg_sq"):
                compare(state[p][slot], rule.state[q][slot], (i, key, slot))

    if bridge:
        b.safetensors.save_model(model, root/"output.safetensors")
        exported = load_file(root/"output.safetensors")
        ref.load_state_dict(exported)
        for key, value in model.state_dict().items():
            compare(value, exported[key], ("exported weight", key), tol=0.)
        with b.no_grad(), torch.no_grad():
            compare(model(bx), ref(x), "round-trip prediction")
    return len(lengths), bridge


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(384)
    b.manual_seed(719)
    compare, cases = Compare(), []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Using padding='same' with even kernel lengths")
        filters(compare, cases)
    pooling(compare, cases)
    with TemporaryDirectory() as tmp:
        updates, bridge = train(compare, Path(tmp))
    status = "exchanged both ways" if bridge else "skipped (install safetensors)"
    print(f"PyTorch {torch.__version__}, {len(cases)} signal cases, {updates} AdamW steps, "
          f"{compare.values:,} values, max absolute error {compare.peak:.6g}, SafeTensors {status}")


if __name__ == "__main__":
    main()
