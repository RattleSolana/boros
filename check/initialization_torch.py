#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check initialization formulas against CPU PyTorch with independent random streams."""

import math
from pathlib import Path
from random import Random
import sys

import torch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boros as b
from boros.nn import init


def deterministic():
    count = 0
    for name, shape, kwargs in [
        ("constant_", (), dict(val=-.25)), ("zeros_", (2, 3), {}), ("ones_", (2,), {}),
        ("eye_", (5, 3), {}), ("eye_", (3, 7), {}), ("eye_", (1, 1), {}),
        ("dirac_", (5, 3, 4), {}), ("dirac_", (6, 2, 5), dict(groups=3)),
        ("dirac_", (8, 3, 2, 3), dict(groups=4)), ("dirac_", (4, 1, 3, 2, 4), dict(groups=2)),
    ]:
        actual = b.nn.Parameter(b.full(shape, -1.))
        ref = torch.nn.Parameter(torch.full(shape, -1., dtype=torch.float64))
        assert getattr(init, name)(actual, **kwargs) is actual
        assert getattr(torch.nn.init, name)(ref, **kwargs) is ref
        assert actual.tolist() == ref.tolist(), (name, shape)
        assert actual.requires_grad == ref.requires_grad and actual.is_leaf == ref.is_leaf
        count += actual.numel()
    return count


def gains():
    cases = [(name, None) for name in (
        "linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d",
        "conv_transpose3d", "sigmoid", "tanh", "relu", "leaky_relu", "selu",
    )] + [("leaky_relu", slope) for slope in (-1., 0, .2, math.sqrt(5))]
    for name, param in cases:
        assert init.calculate_gain(name, param) == torch.nn.init.calculate_gain(name, param)
    return len(cases)


def run(shape, name, kwargs, distribution, first, second):
    # Test each library against its own primitive sampler. Equal seeds do
    # not imply matching random variates between PyTorch and Boros.
    seed = 916
    generator = torch.Generator().manual_seed(seed)
    actual = torch.empty(shape, dtype=torch.float64)
    getattr(torch.nn.init, name)(actual, **kwargs, generator=generator)
    expected = torch.empty_like(actual)
    generator.manual_seed(seed)
    getattr(expected, distribution + "_")(first, second, generator=generator)
    assert torch.equal(actual, expected), ("PyTorch", name, shape, kwargs)

    rng = Random(seed)
    sample = b.zeros(shape)
    getattr(init, name)(sample, **kwargs, generator=rng)
    rng.seed(seed)
    draw = rng.uniform if distribution == "uniform" else rng.gauss
    expected = [draw(first, second) for _ in range(sample.numel())]
    assert list(memoryview(sample._node.read()).cast("d")) == expected, ("Boros", name, shape, kwargs)
    return sample.numel()


def distributions():
    count = total = 0
    for shape in [(11, 17), (6, 5, 3), (8, 2, 3, 2), (4, 3, 2, 3, 2)]:
        spatial = math.prod(shape[2:])
        inputs, outputs = shape[1] * spatial, shape[0] * spatial
        total += run(shape, "normal_", dict(mean=.5, std=.125), "normal", .5, .125)
        total += run(shape, "uniform_", dict(a=-1., b=2.5), "uniform", -1., 2.5)
        count += 2
        cases = [("xavier", dict(gain=g), g*math.sqrt(2/(inputs+outputs))) for g in (1., 1.5)]
        for mode, fan in (("fan_in", inputs), ("fan_out", outputs)):
            for activation, a in (("relu", 0), ("leaky_relu", .2), ("leaky_relu", math.sqrt(5)),
                                  ("sigmoid", 0), ("tanh", 0), ("selu", 0)):
                gain = torch.nn.init.calculate_gain(activation, a)
                cases.append(("kaiming", dict(mode=mode, nonlinearity=activation, a=a),
                              gain/math.sqrt(fan)))
        for method, kwargs, std in cases:
            bound = math.sqrt(3) * std
            total += run(shape, method + "_uniform_", kwargs, "uniform", -bound, bound)
            total += run(shape, method + "_normal_", kwargs, "normal", 0., std)
            count += 2
    return count, total


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"PyTorch {torch.__version__}, {gains()} gains and {deterministic()} fixed values matched")
    count, total = distributions()
    print(f"{count} distribution cases matched each library's seeded sampler on {total:,} values each")
