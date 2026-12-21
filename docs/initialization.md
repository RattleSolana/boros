# Initialize a custom network

Use `nn.init` to set weights and biases before the first forward pass. The functions fill an existing `Parameter` or numeric leaf tensor and return that same object. A layer keeps its usual constructor defaults until you change them.

```python
import boros as b
from boros import nn
from boros.nn import init

def initialize(layer):
    if isinstance(layer, nn.Linear):
        init.xavier_uniform_(layer.weight, gain=init.calculate_gain("tanh"))
        if layer.bias is not None:
            init.zeros_(layer.bias)

b.manual_seed(13)
encoder = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 2), nn.Tanh())
encoder.apply(initialize)
assert encoder[0].bias.tolist() == [0.] * 8
assert encoder(b.ones(3, 4)).shape == (3, 2)
```

`Module.apply(fn)` visits children before their parent in registration order and returns the root module. Boros visits a shared module once, even when two branches refer to it. If two distinct modules share a parameter, take care to initialize that parameter only once.

## Pick a distribution

| Function | Effect |
|---|---|
| `zeros_(w)`, `ones_(w)`, `constant_(w, val)` | Fill all elements, including scalar leaves. |
| `uniform_(w, a=0., b=1.)` | Sample between the ordered endpoints. |
| `normal_(w, mean=0., std=1.)` | Sample with the given mean and nonnegative standard deviation. |
| `xavier_uniform_(w, gain=1.)`, `xavier_normal_(w, gain=1.)` | Use standard deviation `gain * sqrt(2 / (fan_in + fan_out))`. |
| `kaiming_uniform_(w, a=0, mode="fan_in", nonlinearity="leaky_relu")`, `kaiming_normal_(...)` | Use standard deviation `calculate_gain(nonlinearity, a) / sqrt(fan)`. Set `mode="fan_out"` for backward variance. |
| `eye_(w)` | Set a rectangular matrix to the identity on its main diagonal. |
| `dirac_(w, groups=1)` | Set the central taps of a rank 3, 4 or 5 filter bank to an identity within each group. |

The Xavier and Kaiming formulas use weights shaped `(outputs, inputs, *kernel)`, as in [PyTorch initialization](https://docs.pytorch.org/docs/2.16/nn.init.html). Each fan counts channels on its axis times the kernel size. For grouped convolution the second axis holds the input channels **per group**. Uniform variants sample symmetrically with half-width `sqrt(3) * std`. Initialize the original weight leaf directly. A transposed expression such as `w.T` has its own graph node.

`calculate_gain` accepts `linear`, `sigmoid`, `tanh`, `relu`, `leaky_relu`, `selu`, and the `conv1d` through `conv3d` names including their `conv_transpose` variants. For leaky ReLU, pass the negative slope as the second argument. Its default in `calculate_gain` is 0.01. Kaiming's `a` defaults to zero.

```python
conv = nn.Conv2d(4, 4, kernel_size=3, padding=1, groups=2, bias=False)
init.dirac_(conv.weight, groups=conv.groups)
x = b.randn(1, 4, 5, 5)
assert conv(x).tolist() == x.tolist()

hidden = nn.Linear(16, 32)
init.kaiming_normal_(hidden.weight, nonlinearity="relu")
init.zeros_(hidden.bias)
```

## Reproduce an initialization

`b.manual_seed` controls initialization, dropout and the other Boros host draws. A [training checkpoint](weights.md#resume-between-updates) saves that stream, including any spare Gaussian draw. PyTorch and Boros use different generators, so equal seeds need not produce equal weights. To start both with identical values, [exchange the weights](weights.md#exchange-weights).

Pass a separate Python `random.Random` to any random initializer to avoid advancing the Boros generator. Save that generator's state yourself if you need to continue its sequence.

```python
from random import Random

w = b.zeros(3, 5)
init.uniform_(w, -.1, .1, generator=Random(7))
other = init.uniform_(b.zeros_like(w), -.1, .1, generator=Random(7))
assert w.tolist() == other.tolist()
```

Each initializer runs without recording gradients. It preserves `requires_grad`, any existing gradient and optimizer references. A successful change invalidates backward through an earlier forward pass using that leaf. Clear stale gradients and rebuild the optimizer if you want a fresh training history. Invalid settings or samples outside Boros' finite range of ±`2**500` leave the target and generator unchanged. Each call is independent. If an `apply` callback fails, earlier callbacks may already have changed other layers.

The host chooses the initial values. A [recorded graph run](autograd.md#replay-custom-training) checks the starting bytes and subsequent computation. It cannot establish which initialization routine produced them.

Run [the native tests](../check/initialization.py) with `python3 -B check/initialization.py`. With PyTorch installed, [the formula checks](../check/initialization_torch.py) compare gains and fixed values directly and test each random distribution against its library's seeded sampler.
