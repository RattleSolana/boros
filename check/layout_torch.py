#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare multidimensional layouts and their pullbacks with CPU autograd."""

import torch
from graph_torch import Compare, b


def check(compare, cases, name, tensors, fn, reference=None):
    xs = [t.detach().clone().requires_grad_() for t in tensors]
    inputs = [b.tensor(x.detach().tolist(), requires_grad=True) for x in xs]
    expected = (reference or fn)(torch, *xs)
    actual = fn(b, *inputs)
    compare(actual, expected, name)
    seed = torch.randn_like(expected)
    expected.backward(seed)
    actual.backward(seed.tolist())
    for i, (x, bx) in enumerate(zip(xs, inputs, strict=True)):
        compare(bx.grad, x.grad, (name, i))
    cases.append(name)


def main():
    torch.manual_seed(403)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    compare, cases = Compare(), []

    def test(*args):
        check(compare, cases, *args)

    x = torch.randn(3, 4, 5, 7)
    extremes = torch.tensor([-1.e30, -.5, 0., .5, 1.e30])
    test("clamp extremes", [extremes], lambda _, v: v.clamp(-1., 1.))
    test("clamp tiled", [torch.randn(3, 37, 41)], lambda _, v: v.clamp(max=.3))
    test("permutation", [x], lambda _, v: v.permute(2, 0, 3, 1).transpose(-1, -3))
    test("strided", [x], lambda _, v: v[1:, None, -1, ..., 1::2])
    test("negative", [x], lambda _, v: v[::-1, :, 4:0:-2],
         lambda t, v: t.flip(v, (0, 2))[:, :, :4:2])
    test("repeated", [x], lambda _, v: v[[2, 0, 2, -2, -2]])
    test("index_select", [x], lambda t, v: v.index_select(1, t.tensor([1, 3, 2, 1])))
    test("expanded", [x, torch.randn(1, 5, 1), torch.randn(7)],
         lambda _, v, a, c: (v * a) / (1 + c.square()) - a)
    test("broadcast", [torch.randn(1, 1, 2, 1)], lambda _, v: v.expand(4, 3, -1, 6))
    test("transpose", [x], lambda _, v: v.transpose(1, -1).reshape(3, 35, -1))
    test("squeeze", [x], lambda _, v: v.unsqueeze(1).squeeze(1).flatten(1))
    test("rank-eight", [torch.randn(2, 3, 1, 2, 1, 3, 4, 1)],
         lambda _, v: v.sum((0, 3, 4, 5)).transpose(0, 3))
    for axis in (0, 1, 2, -1):
        test("sum", [x], lambda _, v, a=axis: v.sum(a, True))
        test("mean", [x], lambda _, v, a=axis: v.mean(a))
        test("variance", [x], lambda _, v, a=axis: v.var(dim=a, correction=1))
        test("softmax", [x], lambda _, v, a=axis: v.softmax(a) + v.log_softmax(a))
        test("max", [x], lambda _, v, a=axis: v.max(dim=a, keepdim=True).values)
        compare(b.tensor(x.tolist()).argmax(axis), x.argmax(axis), "argmax")
        test("concatenate", [x], lambda t, v, a=axis: t.cat([v, v*.7, v], dim=a))
        test("stack", [x], lambda t, v, a=axis: t.stack([v, v*.3, v], dim=a))
    test("mean tuple", [x], lambda _, v: v.mean((0, -1), keepdim=True))
    test("max all", [x], lambda _, v: v.max())
    compare(b.tensor(x.tolist()).argmax(), x.argmax(), "flat argmax")
    test("ties", [torch.tensor([[-2., -2., -3.], [0., -0., 0.]])],
         lambda _, v: v.max(dim=1).values)
    ix = torch.randint(0, 5, (3, 3, 6, 4)).tolist()
    test("gather", [x], lambda t, v: v.gather(2, t.tensor(ix)))
    test("scatter add", [x, torch.randn(3, 3, 6, 4)],
         lambda t, v, src: v.scatter_add(2, t.tensor(ix), src))
    for pad in (None, 1, -1):
        test("embedding", [torch.randn(5, 9)],
             lambda t, v, p=pad: t.nn.functional.embedding(t.tensor([[0, 0, 1], [2, 4, 0]]), v, p))
    test("batched row tiling", [torch.randn(3, 37, 49, 7), torch.randn(1, 37, 7, 4)],
         lambda _, x, y: x @ y)
    test("batched inner tiling", [torch.randn(72, 4, 61), torch.randn(72, 61, 5)],
         lambda _, x, y: x @ y)
    test("shared row tiling", [torch.randn(70, 61, 4), torch.randn(4, 5)],
         lambda _, x, y: x @ y)
    test("row tiling", [torch.randn(68, 63, 7)], lambda _, v: v.softmax(-1))
    for left, right in (((5,), (2, 3, 5, 7)), ((2, 3, 7, 5), (5,)),
                        ((2, 1, 3, 4), (1, 5, 4, 2)), ((3, 5, 9), (3, 9, 4)),
                        ((2, 3, 4, 5), (5, 6))):
        test("batched matmul", [torch.randn(left), torch.randn(right)], lambda _, v, w: v @ w)
    print(f"{len(cases)} graph cases plus argmax, {compare.values} values, "
          f"max |error| {compare.peak:.6g}, PyTorch {torch.__version__}")


if __name__ == "__main__":
    main()
