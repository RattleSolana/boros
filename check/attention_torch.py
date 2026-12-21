#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare checked attention, visibility, score bias and gradients on CPU."""

import torch
from graph_torch import Compare, b
from layout_torch import check


def attention(compare, cases):
    def test(name, dims, **kwargs):
        args = [torch.randn(s) for s in dims]

        def run(t, *inputs):
            return t.nn.functional.scaled_dot_product_attention(*inputs, **kwargs)

        check(compare, cases, name, args, run)

    for shape in ((), (3,), (2, 4)):
        sizes = [shape+(7, 5), shape+(9, 5), shape+(9, 6)]
        test("dense", sizes)
        test("causal", sizes, is_causal=True)
        test("scaled", sizes, scale=.37)
        test("zero", sizes, scale=0.0)
    test("broadcast", [(1, 5, 9, 4), (3, 1, 11, 4), (1, 5, 11, 3)])
    test("grouped", [(3, 6, 5, 7), (3, 2, 9, 7), (3, 2, 9, 4)], enable_gqa=True)
    test("multiquery", [(4, 8, 9, 3), (4, 1, 9, 3), (4, 1, 9, 3)],
         enable_gqa=True, is_causal=True)
    test("tiled", [(23, 4, 47, 3), (23, 4, 11, 3), (23, 4, 11, 4)], is_causal=True)

    q = torch.randn(3, 5, 7, 4)
    k = torch.randn(3, 5, 9, 4)
    v = torch.randn(3, 5, 9, 6)
    for shape in ((7, 9), (1, 1, 7, 9), (3, 1, 7, 9), (3, 5, 7, 9), (1, 9)):
        mask = torch.rand(shape) < .6
        mask[..., 0, :] = False

        flags = mask.tolist()

        def fn(t, x, y, z, keep=flags):
            return t.nn.functional.scaled_dot_product_attention(x, y, z, attn_mask=t.tensor(keep))

        check(compare, cases, "visibility", [q, k, v], fn)

        def additive(t, a, b, c, d):
            return t.nn.functional.scaled_dot_product_attention(a, b, c, attn_mask=d)

        check(compare, cases, "score bias", [q, k, v, torch.randn(shape)], additive)

    # A finite hidden logit much larger than every visible one must not
    # change the normalization or contribute a derivative.
    check(compare, cases, "hidden high", [torch.tensor([[1.]]),
          torch.tensor([[1.e80], [-9000.], [-8999.]]), torch.randn(3, 7)],
          lambda t, q, k, v: t.nn.functional.scaled_dot_product_attention(
              q, k, v, attn_mask=t.tensor([[False, True, True]])))


def main():
    b.manual_seed(1007)
    torch.manual_seed(301)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    compare, cases = Compare(), []
    attention(compare, cases)
    print(f"PyTorch {torch.__version__}: {len(cases)} attention cases, "
          f"{compare.values:,} values, max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
