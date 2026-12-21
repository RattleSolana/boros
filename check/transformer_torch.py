#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check attention projection layouts and complete Transformer updates against PyTorch."""

import torch
from graph_torch import Compare, b


def match(model, ref):
    state = {k: torch.tensor(v.tolist()) for k, v in model.state_dict().items()}
    ref.load_state_dict(state, strict=True)
    assert set(state) == set(ref.state_dict())


def pair(shape):
    x = torch.randn(shape, requires_grad=True)
    return b.tensor(x.detach().tolist(), requires_grad=True), x


def grads(compare, model, ref, inputs):
    for name, p in model.named_parameters():
        compare(p.grad, ref.get_parameter(name).grad, (name, "parameter gradient"))
    for u, v in inputs:
        compare(u.grad, v.grad, "input gradient")


def mha(compare, **options):
    cross = options.pop("cross", False)
    single = options.pop("single", False)
    per_head = options.pop("per_head", False)
    bias_mask = options.pop("bias_mask", False)
    average = options.pop("average", True)
    weights = options.pop("weights", True)
    causal = options.pop("causal", False)
    base = 12
    n, h, length, source = (1 if single else 3), 3, 5, (7 if cross else 5)

    def shape(steps, dim):
        if single:
            return steps, dim
        return (n, steps, dim) if options.get("batch_first") else (steps, n, dim)

    model = b.nn.MultiheadAttention(base, h, **options)
    ref = torch.nn.MultiheadAttention(base, h, **options)
    match(model, ref)
    x = pair(shape(length, base))
    k = pair(shape(source, options.get("kdim", base))) if cross else x
    v = pair(shape(source, options.get("vdim", base))) if cross else x
    dims = (n*h, length, source) if per_head else (length, source)
    pad = torch.zeros((n, source), dtype=torch.bool)
    pad[:, -1] = True
    if single:
        pad = pad[0]
    if causal:
        mask = torch.ones((length, source), dtype=torch.bool).triu(1)
    elif bias_mask:
        mask = torch.randn(dims, requires_grad=True)
        pad = pad.double() * -1000
    else:
        mask = torch.rand(dims) < .25
        mask[..., 0] = False
    bm = b.tensor(mask.detach().tolist(), requires_grad=bias_mask)
    common = {"average_attn_weights": average, "need_weights": weights}
    z, w = ref(x[1], k[1], v[1], key_padding_mask=pad, attn_mask=mask, **common)
    actual, bw = model(x[0], k[0], v[0], key_padding_mask=b.tensor(pad.tolist()),
                       attn_mask=None if causal else bm, is_causal=causal, **common)
    compare(actual, z, "attention projection")
    compare(bw, w, "attention weights")
    loss, bloss = z.square().sum(), actual.square().sum()
    if weights:
        loss, bloss = loss + .3*w.square().sum(), bloss + .3*bw.square().sum()
    loss.backward()
    bloss.backward()
    inputs = [x, k, v] if cross else [x]
    if bias_mask:
        inputs.append((bm, mask))
    grads(compare, model, ref, inputs)


def models(compare):
    configs = (
        {}, {"batch_first": True, "average": False, "per_head": True},
        {"batch_first": True, "bias": False, "weights": False, "causal": True},
        {"cross": True, "kdim": 4, "vdim": 7, "bias_mask": True},
        {"single": True, "cross": True, "average": False, "add_zero_attn": True},
        {"single": True, "causal": True, "bias": False, "per_head": False},
        {"cross": True, "per_head": True, "bias_mask": True, "add_bias_kv": True},
        {"batch_first": True, "cross": True, "add_bias_kv": True, "add_zero_attn": True},
    )
    for cfg in configs:
        mha(compare, **cfg)
    return len(configs)


def transformer(compare, first):
    kwargs = {"d_model": 12, "nhead": 3, "num_encoder_layers": 2, "num_decoder_layers": 2,
              "dim_feedforward": 25, "dropout": 0., "batch_first": first,
              "norm_first": first, "bias": not first}
    model = b.nn.Transformer(**kwargs)
    ref = torch.nn.Transformer(**kwargs)
    match(model, ref)
    opt = b.optim.SGD(model.parameters(), lr=.015, momentum=.8)
    rule = torch.optim.SGD(ref.parameters(), lr=.015, momentum=.8, foreach=False)
    for step in range(5):
        opt.zero_grad()
        rule.zero_grad()
        src = pair((3, 8, 12) if first else (8, 3, 12))
        dst = pair((3, 5, 12) if first else (5, 3, 12))
        blocked = torch.ones(5, 5, dtype=torch.bool).triu(1)
        pad = torch.zeros(3, 8, dtype=torch.bool)
        pad[0, -2:] = True
        pad[1, -1:] = True
        out = ref(src[1], dst[1], tgt_mask=blocked, src_key_padding_mask=pad,
                  memory_key_padding_mask=pad)
        value = model(src[0], dst[0], tgt_is_causal=True, src_key_padding_mask=pad.tolist(),
                      memory_key_padding_mask=pad.tolist())
        compare(value, out, "transformer output")
        goal = torch.randn_like(out)
        loss = torch.nn.functional.mse_loss(out, goal)
        bloss = b.nn.functional.mse_loss(value, goal.tolist())
        loss.backward()
        bloss.backward()
        compare(bloss, loss, "transformer loss")
        grads(compare, model, ref, [src, dst])
        opt.step()
        rule.step()
        for name, param in model.named_parameters():
            p = ref.get_parameter(name)
            compare(param, p, ("update", step, name))
            compare(opt.state[param]["momentum_buffer"], rule.state[p]["momentum_buffer"],
                    ("momentum", step, name))


def criteria(compare):
    cases = 0
    for shape in ((5,), (7, 5), (3, 5, 4), (2, 5, 3, 4)):
        axis = 0 if len(shape) == 1 else 1
        dims = shape[:axis]+shape[axis+1:]
        y = torch.randint(0, 5, dims)
        if y.ndim:
            y[0] = -7
        probs = torch.randn(shape).softmax(axis)
        for reduction in ("none", "mean", "sum"):
            for smooth in (0., .2):
                for weight in (None, torch.rand(5)+.2):
                    w = b.tensor(weight.tolist()) if weight is not None else None
                    opts = {"label_smoothing": smooth, "reduction": reduction}
                    for target, ignore in ((y, -7), (probs, -100)):
                        x, ref = pair(shape)
                        actual = b.nn.CrossEntropyLoss(w, ignore_index=ignore, **opts)(
                            x, target.tolist())
                        expected = torch.nn.CrossEntropyLoss(weight, ignore_index=ignore, **opts)(
                            ref, target)
                        compare(actual, expected, (shape, reduction, smooth, "loss"))
                        grad = torch.randn_like(expected)
                        actual.backward(grad.tolist())
                        expected.backward(grad)
                        compare(x.grad, ref.grad, (shape, reduction, smooth, "gradient"))
                        cases += 1
                x, ref = pair(shape)
                actual = b.nn.NLLLoss(ignore_index=-7, reduction=reduction)(x, y.tolist())
                expected = torch.nn.NLLLoss(ignore_index=-7, reduction=reduction)(ref, y)
                actual.sum().backward()
                expected.sum().backward()
                compare(actual, expected, "NLL loss")
                compare(x.grad, ref.grad, "NLL gradient")
                cases += 1
    return cases


def clipping(compare):
    for norm in (1., 2., float("inf")):
        inputs = [pair((i, i+1)) for i in range(1, 6)]
        params, refs = zip(*inputs, strict=True)
        for a, ref in inputs[:4]:
            ref.grad = torch.randn_like(ref)
            a.grad = b.tensor(ref.grad.tolist())
        total = b.nn.utils.clip_grad_norm_(params, 3.1, norm)
        expected = torch.nn.utils.clip_grad_norm_(refs, 3.1, norm, foreach=False)
        compare(total, expected, "gradient norm")
        for a, ref in inputs:
            compare(a.grad, ref.grad, "norm clip")
        b.nn.utils.clip_grad_value_(params, .22)
        torch.nn.utils.clip_grad_value_(refs, .22, foreach=False)
        for a, ref in inputs:
            compare(a.grad, ref.grad, "value clip")


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    b.manual_seed(1043)
    torch.manual_seed(694)
    compare = Compare()
    configs = models(compare)
    transformer(compare, False)
    transformer(compare, True)
    losses = criteria(compare)
    clipping(compare)
    print(f"PyTorch {torch.__version__}: {configs} attention configurations, 10 transformer steps, "
          f"{losses} losses, clipping, {compare.values:,} values, max absolute error {compare.peak:.6g}")


if __name__ == "__main__":
    main()
