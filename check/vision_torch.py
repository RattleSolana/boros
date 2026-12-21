#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check CPU vision layers, live normalization buffers and an AdamW training run."""

import torch
from graph_torch import Compare, b
from layout_torch import check


def spatial(compare, cases):
    def test(*args):
        check(compare, cases, *args)

    x = torch.randn(3, 4, 11, 10)
    for groups, outputs in ((1, 6), (2, 6), (4, 8)):
        w = torch.randn(outputs, 4//groups, 3, 2)
        bias = torch.randn(outputs)
        test("convolution", [x, w, bias],
             lambda t, v, k, a, g=groups:
             t.nn.functional.conv2d(v, k, a, (2, 1), (2, 1), (2, 1), g))
        test("same", [x[0], w], lambda t, v, k, g=groups:
             t.nn.functional.conv2d(v, k, groups=g, padding="same"))
    test("valid", [x, torch.randn(5, 4, 1, 1)],
         lambda t, v, k: t.nn.functional.conv2d(v, k, padding="valid"))
    test("tiled", [torch.randn(9, 2, 23, 21), torch.randn(4, 2, 3, 3)],
         lambda t, v, k: t.nn.functional.conv2d(v, k, padding=1))
    for mode in ("reflect", "replicate", "circular"):
        for value, pads, dilation in ((x[0], "same", (1, 3)), (x, (1, 2), (2, 1))):
            layer = b.nn.Conv2d(4, 8, (4, 2), groups=2, padding_mode=mode, padding=pads,
                                dilation=dilation, device="cpu", dtype=b.float64)
            ref = torch.nn.Conv2d(4, 8, (4, 2), groups=2, padding_mode=mode, padding=pads,
                                  dilation=dilation)
            layer.load_state_dict({k: v.tolist() for k, v in ref.state_dict().items()})
            test(("padding", mode, pads), [value], lambda _, t, op=layer: op(t),
                 lambda _, t, op=ref: op(t))
            for name, parameter in layer.named_parameters():
                compare(parameter.grad, ref.get_parameter(name).grad, (mode, name))
    for ceil in (True, False):
        for include in (True, False):
            test("average", [x], lambda t, v, c=ceil, i=include:
                 t.nn.functional.avg_pool2d(v, (3, 2), (3, 2), (1, 1), c, i))
        test("override", [x[0]], lambda t, v, c=ceil:
             t.nn.functional.avg_pool2d(v, 3, 2, 1, c, divisor_override=4))
        for a in (x, x[0], -torch.randint(1, 5, x.shape).double()):
            def pool(t, v, flag=ceil):
                return t.nn.functional.max_pool2d(v, (3, 2), (2, 2), 1, (2, 1), flag, True)

            test("maximum", [a], lambda t, v, f=pool: f(t, v)[0])
            compare(pool(b, b.tensor(a.tolist()))[1], pool(torch, a)[1], "max indices", tol=0)
    for shape in (1, (3, 4), (None, 2), (12, 13), (1, 5)):
        test("adaptive", [x], lambda t, v, s=shape: t.nn.functional.adaptive_avg_pool2d(v, s))
    test("fold", [x], lambda t, v: t.nn.Fold((11, 10), (2, 3), 2, 1, (1, 2))(
        t.nn.Unfold((2, 3), 2, 1, (1, 2))(v)))
    test("layer norm", [x, torch.randn(11, 10), torch.randn(11, 10)],
         lambda t, v, w, a: t.nn.functional.layer_norm(v, (11, 10), w, a))
    for groups in (1, 2, 4):
        test("group norm", [x, torch.randn(4), torch.randn(4)],
             lambda t, v, w, a, g=groups: t.nn.functional.group_norm(v, g, w, a))


def normalization(compare, cases):
    for shape in ((6, 4), (4, 4, 5), (3, 4, 7, 6)):
        kind = "BatchNorm1d" if len(shape) < 4 else "BatchNorm2d"
        for momentum, track in ((0.14, True), (None, True), (0., False)):
            def make(module, name=kind, m=momentum, stats=track):
                return getattr(module, name)(4, momentum=m, track_running_stats=stats,
                                              affine=stats)

            layer, ref = make(b.nn), make(torch.nn)
            for step in range(4):
                layer.train(step < 3)
                ref.train(step < 3)
                x = torch.randn(shape) + step
                check(compare, cases, "batch norm", [x], lambda _, v, f=layer: f(v),
                      lambda _, v, f=ref: f(v))
                for name, value in layer.state_dict().items():
                    compare(value, ref.state_dict()[name], (kind, step, name))
                for name, p in layer.named_parameters():
                    compare(p.grad, ref.get_parameter(name).grad, (kind, step, name, "grad"))


def cnn(nn):
    return nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4), nn.ReLU(),
        nn.MaxPool2d(2), nn.Conv2d(4, 6, 3, padding=1, groups=2),
        nn.AvgPool2d(2), nn.Flatten(), nn.Linear(24, 5),
    )


def train(compare):
    model, ref = cnn(b.nn), cnn(torch.nn)
    ref.load_state_dict({k: torch.tensor(v.tolist()) for k, v in model.state_dict().items()})
    opt = b.optim.AdamW(model.parameters(), lr=.003, weight_decay=.02)
    rule = torch.optim.AdamW(ref.parameters(), lr=.003, weight_decay=.02, foreach=False)
    for step in range(12):
        model.train()
        ref.train()
        opt.zero_grad()
        rule.zero_grad()
        x = torch.randn(5 + step % 3, 2, 9, 9, requires_grad=True)
        y = torch.randint(0, 5, (len(x),))
        bx = b.tensor(x.detach().tolist(), requires_grad=True)
        z, bz = ref(x), model(bx)
        loss = torch.nn.functional.cross_entropy(z, y)
        bloss = b.nn.functional.cross_entropy(bz, y.tolist())
        loss.backward()
        bloss.backward()
        compare(bz, z, ("logits", step))
        compare(bloss, loss, ("loss", step))
        compare(bx.grad, x.grad, ("input", step))
        opt.step()
        rule.step()
        for name, p in model.named_parameters():
            rp = ref.get_parameter(name)
            compare(p.grad, rp.grad, (step, name, "gradient"))
            for slot in ("exp_avg", "exp_avg_sq"):
                compare(opt.state[p][slot], rule.state[rp][slot], (step, name, slot))
        for name, value in model.state_dict().items():
            compare(value, ref.state_dict()[name], (step, name))
        with b.no_grad(), torch.no_grad():
            compare(model.eval()(bx), ref.eval()(x), ("eval", step))


def rms_norm(compare, cases):
    for shape, dims in (((17,), (17,)), ((3, 5, 11), (11,)),
                        ((3, 2, 5, 7), (5, 7)), ((5, 4, 7), (5, 4, 7)),
                        ((2, 1, 3, 1, 2, 2, 1, 5), (2, 1, 5))):
        for eps in (None, 1e-6, 0.):
            x = torch.randn(shape)
            check(compare, cases, "rms with weight", [x, torch.randn(dims)],
                  lambda t, v, w, d=dims, e=eps: t.nn.functional.rms_norm(v, d, w, e))
            check(compare, cases, "rms without weight", [x],
                  lambda t, v, d=dims, e=eps: t.nn.RMSNorm(d, eps=e, elementwise_affine=False)(v))
    check(compare, cases, "rms at zero", [torch.zeros(7, 31)],
          lambda t, v: t.nn.RMSNorm(31)(v))


def main():
    torch.manual_seed(425)
    b.manual_seed(235)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    compare, cases = Compare(), []
    spatial(compare, cases)
    normalization(compare, cases)
    train(compare)
    rms_norm(compare, cases)
    print(f"PyTorch {torch.__version__}: {len(cases)} vision and normalization cases, 12 CNN AdamW steps, "
          f"{compare.values:,} values, max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
