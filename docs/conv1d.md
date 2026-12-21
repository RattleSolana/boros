# Classify time series with 1D convolutions

Use `nn.Conv1d` on a batch of signals with shape `(batch, channels, length)` or one signal with shape `(channels, length)`. Each sensor or feature is a channel. For data arranged as `(batch, time, features)`, call `x.transpose(1, 2)` first.

This example classifies synthetic vibration recordings into two frequency bands. Each window has one channel and 32 samples. Amplitude, phase, frequency and noise vary independently across windows. Follow the [CPU runtime setup](runtime.md#build-once), then run the example locally.

```python
import math
import random

import boros as b
from boros import nn

def windows(seed, count):
    rng = random.Random(seed)
    labels = [i % 2 for i in range(count)]
    signals = []
    for label in labels:
        cycles = rng.uniform(5.5, 8) if label else rng.uniform(1.5, 3)
        phase = rng.uniform(0, math.tau)
        amp = rng.uniform(.7, 1.3)
        wave = [amp * math.sin(phase + math.tau * cycles * t / 32)
                + rng.gauss(0, .2) for t in range(32)]
        signals.append([wave])
    return b.tensor(signals), labels

b.manual_seed(41)
x, y = windows(8, 48)
test_x, test_y = windows(19, 80)
model = nn.Sequential(
    nn.Conv1d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
    nn.Conv1d(6, 6, 3, groups=2, padding="same"), nn.ReLU(),
    nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(6, 2),
)
rule = b.optim.AdamW(model.parameters(), lr=.04)
for step in range(25):
    rule.zero_grad()
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    rule.step()
    if step in (0, 24):
        print(step + 1, round(loss.item(), 5))
with b.no_grad():
    predicted = model.eval()(test_x).argmax(1).tolist()
    correct = sum(a == y for a, y in zip(predicted, test_y, strict=True))
    print(f"{correct}/{len(test_y)} correct")
```

With these seeds, training cross-entropy fell from 0.69549 to 0.00020 before update 25. The model classified all 80 held-out windows correctly. Always predicting one class scores 40 out of 80. The two synthetic frequency bands are deliberately distinct. To assess real sensor performance, hold out entire recordings or devices before creating overlapping windows.

## Shapes and boundaries

- `nn.Conv1d` and `nn.functional.conv1d` compute cross-correlation. Weights have shape `(out_channels, in_channels // groups, kernel_size)`. Both channel counts must be divisible by `groups`. Use `groups=in_channels` for depthwise filtering. `bias=False` omits the bias.
- Stride, dilation and numeric padding accept integers or one-element tuples. `padding="valid"` uses no padding. `padding="same"` preserves length at stride one. The module also accepts `padding_mode="reflect"`, `"replicate"` and `"circular"`. Reflection requires each pad to be shorter than the signal. Circular padding may wrap once.
- `nn.MaxPool1d` ignores padding, selects the earliest tied sample and can return detached binary64 indices within each channel. With `return_indices=True`, the indices are computed when building the expression. Use separate forward calls if later updates must see fresh indices. A dilated window with no valid sample is rejected because Boros requires finite values.
- `nn.AvgPool1d` includes explicit padding in its divisor by default. Set `count_include_pad=False` to count only observed samples. Both pooling layers support `ceil_mode=True`. `nn.AdaptiveAvgPool1d(n)` averages into exactly `n` bins, including overlapping bins for irregular lengths. Functional equivalents are `max_pool1d`, `avg_pool1d` and `adaptive_avg_pool1d`.

These operators use the checked image kernels with a temporary height of one. Each logical axis and the number of values per filter must fit 4,096. Nonzero padding modes materialize a padded signal, which must also fit that length. Extracted windows, channel groups and surrounding layers share the [graph limits](autograd.md#scope-and-limits) of 4,096 nodes and 16,777,216 primal elements. Reduce batch size or window length if a graph exceeds the budget.

[Training checkpoints](weights.md#resume-between-updates) bind convolution and pooling settings. Plain SafeTensors files carry the weights, so build a matching architecture before loading. Run `python3 -B check/conv1d.py` for hand-calculated gradients, checkpoint continuation and numerical replay. Run `python3 -B check/conv1d_torch.py` with PyTorch for differential tests, plus optional two-way weight exchange with the `safetensors` package.
