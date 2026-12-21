#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare selection, masked fills and live attention gradients to PyTorch."""

import torch
from graph_torch import Compare, b
from layout_torch import check


def choices(compare, cases):
    def test(name, args, fn):
        check(compare, cases, name, args, fn)

    x = torch.tensor([[-2.], [-0.], [1.]])
    y = torch.tensor([0., -1., 1., 2.])
    for op in ("lt", "le", "gt", "ge", "eq", "ne"):
        test(op, [x, y], lambda t, a, c, k=op: t.where(getattr(a, k)(c), a, c))
        test(op+" shared", [x, y], lambda t, a, c, k=op: (a*c).where(getattr(a, k)(c), a+c))

    for shape in ((), (3, 4), (2, 3, 4), (2, 1, 1, 2, 1, 1, 3, 4)):
        z = torch.randn(shape)
        mask = (z < 0).tolist()
        test("three-way broadcasting", [z, x, y], lambda t, m, a, c: t.where(m < 0, a, c))
        test("static", [x, y], lambda t, a, c, flags=mask: t.where(t.tensor(flags), a, c))
        test("scalar fill", [z, x], lambda t, m, a: a.masked_fill(m.ge(0), 0.))
        test("trainable fill", [z, x, torch.randn(())], lambda t, m, a, c: a.masked_fill(m.eq(0.), c))
        test("shared condition", [z, x, y], lambda t, m, a, c: t.where(
            ((m > 0) & (a < c)) | ~t.tensor([True, False, False, True]), a, 2*c))
    test("views", [x, y], lambda t, a, c: t.where(
        (a < c).view(1, 3, 4).expand(2, -1, -1)[:, 1:, :], a[1:], c))
    test("zero branch", [x], lambda t, a: t.where(a < 0, -0., a))
    test("opposite zero branch", [y], lambda t, a: t.where(a >= 0, a, 0.))


def attention(compare, cases):
    def run(t, q, k, v, gate):
        return t.nn.functional.scaled_dot_product_attention(q, k, v, gate > 0)

    for dims in ((3, 5), (2, 1, 3, 5)):
        gate = torch.randn(dims)
        gate[..., 0, :] = -1.
        data = [torch.randn(2, 2, 3, 4), torch.randn(2, 2, 5, 4), torch.randn(2, 2, 5, 2), gate]
        check(compare, cases, "attention", data, run)

    for bias, zero in ((True, False), (False, True), (True, True)):
        kwargs = {"add_bias_kv": bias, "add_zero_attn": zero, "batch_first": True}
        ref = torch.nn.MultiheadAttention(4, 2, **kwargs)
        net = b.nn.MultiheadAttention(4, 2, **kwargs)
        net.load_state_dict({k: v.detach().tolist() for k, v in ref.state_dict().items()})

        def forward(t, q, kv, rows, padding, ref=ref, net=net):
            layer = ref if t is torch else net
            return layer(q, kv, kv, attn_mask=rows < 0, key_padding_mask=padding > 0)[0]

        data = [torch.randn(2, 3, 4), torch.randn(2, 5, 4), torch.randn(3, 5), torch.randn(2, 5)]
        check(compare, cases, ("padded attention", kwargs), data, forward)
        for name, parameter in net.named_parameters():
            compare(parameter.grad, ref.get_parameter(name).grad, name)


def training(compare):
    def objective(x):
        keep = ((x > 0) & (x <= 1)) | x.eq(-1.)
        correction = x.masked_fill((x < -.5) | (x >= .5), 0.)
        return (x.where(keep, -x) + correction*.25).sum()

    start = [-.75, -.125, 0., .125, .75]
    x = b.nn.Parameter(start)
    y = torch.tensor(start, requires_grad=True)
    settings = {"lr": .5, "momentum": .5}
    opt = b.optim.SGD([x], **settings)
    ref = torch.optim.SGD([y], foreach=False, **settings)
    run = opt.run(objective(x), repeat=16)
    assert run.verify()
    losses = []
    for _ in run.losses:
        ref.zero_grad()
        loss = objective(y)
        losses.append(loss.detach())
        loss.backward()
        ref.step()
    compare(b.tensor(run.losses), torch.stack(losses), "losses", tol=0.)
    compare(x, y, "trained values", tol=0.)
    compare(opt.state[x]["momentum_buffer"], ref.state[y]["momentum_buffer"], "momentum", tol=0.)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(341)
    b.manual_seed(416)
    compare, cases = Compare(), []
    with b.session():
        choices(compare, cases)
        attention(compare, cases)
        training(compare)
    print(f"PyTorch {torch.__version__}, {len(cases)} selection cases, 16 SGD steps, "
          f"{compare.values:,} values, max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
