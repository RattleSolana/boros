# Train a recurrent network

Use `nn.RNN`, `nn.GRU` or `nn.LSTM` for dense or [variable-length batches](#pack-variable-length-batches). Use `nn.RNNCell`, `nn.GRUCell` or `nn.LSTMCell` to control one time step at a time. The modules run on the same binary64 CPU graph as [other custom models](autograd.md). Follow the [runtime setup](runtime.md#build-once) first.

For a full dataset, [read MNIST one row at a time](../examples/mnist/README.md#read-a-digit-one-row-at-a-time) and check 40,000 predictions in PyTorch.

## Predict the next character category

Run this example from the checkout root. It learns whether the character following each input is a newline, another kind of whitespace, a letter or underscore, a digit, or punctuation. It reads the recurrent module's source locally. Each window contains 13 characters and supplies 12 input and target pairs. Training uses the first 128 windows. Evaluation uses the last 32, with no shared characters between the two sections.

```python
from pathlib import Path

import boros as b
from boros import nn
from boros.nn import functional as F

def category(ch):
    if ch == "\n":
        return 0
    if ch.isspace():
        return 1
    if ch.isalpha() or ch == "_":
        return 2
    if ch.isdigit():
        return 3
    return 4

def windows(text):
    ids = [category(ch) for ch in text]
    rows = b.tensor([ids[i:i+13] for i in range(0, len(ids)-12, 13)])
    return F.one_hot(rows[:, :-1], 5), rows[:, 1:]

class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(5, 12, batch_first=True)
        self.head = nn.Linear(12, 5)

    def forward(self, x):
        sequence, _ = self.gru(x)
        return self.head(sequence).transpose(1, 2)

text = Path("boros/nn/_recurrent.py").read_text(encoding="utf-8")
assert len(text) >= 160*13
x, y = windows(text[:128*13])
test_x, test_y = windows(text[-32*13:])
b.manual_seed(43)
model = Predictor()
optimizer = b.optim.AdamW(model.parameters(), lr=.04)
with b.session():
    for step in range(30):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        if step in (0, 29):
            print(step + 1, round(loss.item(), 4))

def accuracy(prediction):
    bits = prediction.eq(test_y).tolist()
    return sum(map(sum, bits)) / test_y.numel()

with b.no_grad():
    prediction = model.eval()(test_x).argmax(dim=1)
    print(f"GRU {accuracy(prediction):.1%}")
    print(f"Repeat the previous class {accuracy(test_x.argmax(dim=2)):.1%}")
```

The readout projects every hidden state to five scores. The transpose places the class axis second for `cross_entropy`. The targets have shape `(batch, time)`. Each window starts with a fresh zero state.

On this source text with seed 43, training cross-entropy fell from 1.6986 to 0.7521 before the 30th update. The model classified 76.8% of 384 held-out positions correctly. Predicting the preceding character's category scored 70.8%. These numbers depend on the exact text. This small test measures one file's formatting patterns.

## Carry state between chunks

A sequence module accepts `model(input, hx)`. Omit `hx` for zeros. RNN and GRU return `(output, h_n)`. LSTM takes `hx=(h_0, c_0)` and returns `(output, (h_n, c_n))`. Initial states can require gradients.

Let `T` be time steps, `N` batch size, `I` input size, `H` hidden size, `L` layer count, and `D` the number of directions. `D` is one by default and two with `bidirectional=True`. The exposed width `P` is `H` unless a positive LSTM `proj_size` selects a narrower width.

| Layout | Input | Output | Initial and final hidden | LSTM cell memory |
|---|---|---|---|---|
| Default | `(T,N,I)` | `(T,N,D*P)` | `(L*D,N,P)` | `(L*D,N,H)` |
| `batch_first=True` | `(N,T,I)` | `(N,T,D*P)` | `(L*D,N,P)` | `(L*D,N,H)` |
| Unbatched | `(T,I)` | `(T,D*P)` | `(L*D,P)` | `(L*D,H)` |

The output contains every position of the last layer. Final states include every layer, with the forward direction first in each pair. For a bidirectional network the reverse half of the output at time zero contains the final reverse state of the top layer. A reverse pass needs future input, so use a single direction for streaming.

```python
import boros as b
from boros import nn

memory = nn.LSTM(3, 8, num_layers=2, proj_size=4, batch_first=True)
first, (h, c) = memory(b.randn(2, 5, 3))
assert (first.shape, h.shape, c.shape) == ((2, 5, 4), (2, 2, 4), (2, 2, 8))
second, state = memory(b.randn(2, 3, 3), (h.detach(), c.detach()))
```

Passing `(h, c)` directly lets gradients flow through both chunks. To limit the gradient history, detach both states before the optimizer updates the weights. For RNN or GRU detach just `h`. Start with zeros again when the stream changes. Boros keeps state in the tensors returned to the caller.

A cell accepts one vector `(I,)` or a batch `(N,I)`. Its hidden state has shape `(H,)` or `(N,H)`. The RNN and GRU cells return the new hidden state. The LSTM cell receives and returns a pair of hidden and cell states with the same shape.

## Pack variable-length batches

Padding still updates a dense recurrent state. To skip padding in both directions, pack only the valid prefix of each example. This example trains on seven valid time steps across three signals. The labels in the unused positions deliberately fall outside the two classes.

```python
import boros as b
from boros import nn
from boros.nn import functional as F
from boros.nn.utils import rnn

signals = b.tensor([[[1], [-2], [0], [0]],
                    [[-3], [1], [2], [-1]],
                    [[2], [0], [0], [0]]], requires_grad=True)
labels = b.tensor([[1, 0, -1, -1], [0, 1, 1, 0], [1, -1, -1, -1]])
lengths = [2, 4, 1]

def pack(batch):
    return rnn.pack_padded_sequence(batch, lengths, batch_first=True, enforce_sorted=False)

encoder = nn.LSTM(1, 4, proj_size=2, bidirectional=True)
readout = nn.Linear(4, 2)
rule = b.optim.AdamW([*encoder.parameters(), *readout.parameters()], lr=.01)
encoded, (hidden, cell) = encoder(pack(signals))
scores = readout(encoded.data)
F.cross_entropy(scores, pack(labels).data).backward()
assert signals.grad[0, 2:].abs().max().item() == 0
assert scores.shape == (7, 2)
padded, restored = rnn.pad_packed_sequence(encoded, batch_first=True, total_length=4)
assert padded.shape == (3, 4, 4) and restored.tolist() == lengths
assert hidden.shape == (2, 3, 2) and cell.shape == (2, 3, 4)
rule.step()
```

The default expects nonincreasing lengths. With `enforce_sorted=False`, Boros sorts by decreasing length and keeps ties in input order. Supply initial states in the original batch order. Final states, padded results and returned lengths use that same order. `batch_first` controls the dense axes at packing and unpacking. Inside a `PackedSequence`, `.data` always holds the active rows for each time step. Here `.batch_sizes` is `[3, 2, 1, 1]`. Pack targets with identical lengths and ordering before computing a per-step loss.

For a list of individual tensors, use `rnn.pack_sequence(items, enforce_sorted=False)` and `rnn.unpack_sequence(encoded)`. To stack the list directly, `rnn.pad_sequence` supports left or right padding. Pack only right-padded inputs. `pack_padded_sequence` accepts positive Python integer lengths or a detached Boros vector of integers. Metadata and returned lengths are detached binary64 tensors. Each length must fit the time axis. The total valid row count must fit 4,096 for packing and list padding. Larger batches and long unrolls can also hit the graph limits below.

Run `python3 -B check/packed.py` for sequence isolation, invalid metadata, and exact AdamW replay with dropout. With PyTorch installed, `python3 -B check/packed_torch.py` compares packed rows, padded outputs, states and gradients. A PyTorch 2.16.0 CPU run checked 26,856 values in 25 packed cases and four padding cases. The largest absolute difference was 4.44 × 10⁻¹⁵.

## Continue from a checkpoint

Run this after the predictor example. It saves the trained model, loads it into a fresh instance, and verifies that another update produces the same loss and checkpoint bytes. Use an unused path in a private persistent directory to keep a checkpoint beyond the example. Record the returned digest separately for [later verification](weights.md#resume-between-updates). If a stream needs its current hidden state or data cursor, save those separately.

```python
from tempfile import TemporaryDirectory

def update(net, rule):
    rule.zero_grad()
    value = F.cross_entropy(net(x), y)
    value.backward()
    rule.step()
    return value.item()

with TemporaryDirectory() as directory:
    root = Path(directory)
    model.train()
    head = b.save_checkpoint(root/"start", model, optimizer)
    expected = update(model, optimizer)
    final = b.save_checkpoint(root/"expected", model, optimizer)
    copy = Predictor()
    rule = b.optim.AdamW(copy.parameters())
    b.load_checkpoint(root/"start", copy, rule, expect=head)
    assert update(copy, rule) == expected
    assert b.save_checkpoint(root/"continued", copy, rule) == final
```

For a [closed training run](autograd.md#replay-custom-training), pass scalar objectives to `optimizer.run`. A repeated objective uses the same initial state and dropout mask at every update. Build a fresh expression per step for a fresh mask. Use a regular training loop when the next batch depends on the preceding updated model.

## Weights, dropout and limits

The state dictionary follows PyTorch's parameter names, shapes and gate order. A cell uses `weight_ih`, `weight_hh`, `bias_ih` and `bias_hh`. A sequence appends `_l0`, `_l1` and so on, plus `_reverse` for the reverse direction. `bias=False` omits both biases. Initial values are uniform between `-1/sqrt(H)` and `1/sqrt(H)`. Use `b.manual_seed` for repeatable Boros draws. For cross-framework comparisons transfer the actual weights.

- RNN uses `nonlinearity="tanh"` by default and also supports `"relu"`.
- GRU packs reset, update and candidate rows. Reset multiplies the recurrent candidate projection including its recurrent bias.
- LSTM packs input, forget, candidate and output rows. With `0 < proj_size < hidden_size`, `weight_hr_l0` and its counterparts project each hidden output before recurrence. The cell memory keeps its original width.
- Dropout applies between stacked layers during training. With one layer a nonzero probability raises a warning and has no effect. `eval()` disables dropout. Use `b.no_grad()` to disable recording independently.
- The input projection is shared across time and each recurrent step adds graph nodes. A graph can contain 4,096 nodes and 16,777,216 total primal elements, including surrounding layers and the loss. Each axis, packed gate width and combined output width must fit 4,096. Packed widths are `H`, `3*H` and `4*H` respectively. Larger models can reach the [storage and graph limits](autograd.md#scope-and-limits) sooner. Use shorter chunks with detached states or smaller batches.

Run `python3 -B check/recurrent.py` for the gate equations, state ordering, dropout, chunk gradients, replay and checkpoint continuation. With PyTorch installed, run `python3 -B check/recurrent_torch.py` to compare forward results, gradients of inputs, initial states and parameters, and AdamW moments and updates. A CPU run with PyTorch 2.16.0 compared 82,213 values across 39 configurations and 12 updates. The largest absolute difference was 3.98 × 10⁻¹³. The comparison uses shared weights and deterministic dropout settings. Separate Boros checks exercise random dropout and exact continuation.
