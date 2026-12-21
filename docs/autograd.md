# Train a custom network

Use `boros.nn.Module` when a model needs branches, shared parameters, a custom loss or an explicit training loop. Use [`boros.Sequential.fit`](runtime.md#dense-v2) for the compact dense trainer with a recorded batch schedule, signed checkpoints and exact replay.

Both APIs use binary64 arithmetic on x86-64 Linux with AVX2. Follow [the installation guide](runtime.md#build-once) first. The example runs without NumPy or PyTorch.

```python
import boros as b
from boros import nn, optim
from boros.nn import functional as F

b.manual_seed(13)
x = b.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = [0, 1, 1, 0]
net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
optimizer = optim.AdamW(net.parameters(), lr=0.05)

for _ in range(60):
    optimizer.zero_grad()
    loss = F.cross_entropy(net(x), y)
    loss.backward()
    optimizer.step()

with b.no_grad():
    logits = net.eval()(x)
    assert logits.argmax(dim=1).tolist() == y
    print(F.cross_entropy(logits, y).item())  # approximately 0.00427
```

## Build a residual network

Use an attribute to register a parameter or a submodule. Use `ModuleList` for a variable number of children. Calling the same module twice shares its parameters. Each operation contributes to the gradient of the shared value, and `parameters()` lists each object once.

```python
class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.shared = nn.Linear(width, width)

    def forward(self, x):
        z = self.shared(self.norm(x)).tanh()
        return x + self.shared(z)
```

Run `python3 -B examples/graph/spirals.py` for a [complete classifier](../examples/graph/spirals.py). The model has 747 parameters. On a fixed run with 288 synthetic training examples and 120 full-batch AdamW steps, training cross-entropy decreased from 1.137590 to 0.001153. The held-out draws used a separate seed and 597 of 600 were classified correctly. This small exercise demonstrates the API and shared weights. For a real dataset see [MNIST](../examples/mnist/README.md).

## Inspect a gradient

```python
x = b.tensor([2, 3], requires_grad=True)
z = x * x + x
(dx,) = b.autograd.grad(z, x, grad_outputs=[1, -2])
assert dx.tolist() == [5, -14]
assert x.grad is None
```

- `backward()` uses a seed of one for a one-element result. Supply a seed with exactly the output shape for a vector-Jacobian product. Each call adds to existing gradients. `autograd.grad` returns a tuple without updating `.grad`.
- Leaf gradients are retained by default. Call `retain_grad()` on an intermediate before backward to inspect its gradient. Use `retain_graph=True` for repeated reverse passes through the same graph.
- `detach()` cuts one edge. `no_grad()` stops recording for the current task. `eval()` turns off dropout. These settings are independent.
- `optimizer.zero_grad()` clears gradients to `None`. A missing gradient skips the update, weight decay and step counter for that leaf. A tensor of zeros still triggers an update. Pass `set_to_none=False` to zero existing gradients.
- Optimizer updates replace leaves only after the checked request returns the entire expected result. A stale backward pass through a changed leaf raises an error. Previously computed expressions preserve their values.

## Available operations

| Area | Interface |
|---|---|
| Construction | `tensor`, `as_tensor`, `full`, `zeros`, `ones`, `zeros_like`, `ones_like`, `rand`, `randn`, `manual_seed` |
| Shapes | Up to eight axes. `reshape`, `view`, `transpose`, `permute`, `T`, `squeeze`, `unsqueeze`, `flatten`, `expand` and singleton broadcasting |
| Indexing | Integers, slices, ellipses, new axes and row lists. `index_select`, `gather`, `scatter_add`, `cat`, `stack` |
| Arithmetic | `+`, `-`, `*`, `/`, `@`, `bmm`, square, integer powers from −64 to 64, `sum`, `mean`, `var`, `max`, `sqrt`, `exp`, `log` |
| Layers | `Linear`, `Embedding`, `LayerNorm` over the final axis, `Dropout`, `Flatten`, `Identity`, `ReLU`, `Tanh`, `Sigmoid`, `SiLU`, tanh-approximate `GELU`, `Softmax`, `LogSoftmax` |
| Losses | `MSELoss`, `BCEWithLogitsLoss`, `CrossEntropyLoss` with indices or dense targets and optional label smoothing. Reductions are `mean`, `sum` and `none` |
| Optimizers | `optim.SGD` with optional momentum, `optim.Adam`, `optim.AdamW`. Pass parameters directly or call `settings.bind(parameters)`. One parameter group. Change `optimizer.lr` between steps |
| Output | `item()`, `tolist()`, `argmax()`. Optional `numpy()` and `from_numpy()` copy data |

`nn.Linear(k, n)` stores its weight as `(n, k)` and its bias as `(n,)`. This follows the convention used by [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html). The compact dense trainer stores the transposed weights. `state_dict()` produces detached snapshots. For an in-memory restart, restore both dictionaries with `load_state_dict()`. For transport, [save a training snapshot](weights.md#resume-between-updates) with optimizer state and the Boros random generator. Plain SafeTensors files exchange weights with PyTorch and Candle.

## Work with repeated indices

```python
table = nn.Embedding(5, 4, padding_idx=0)
batch = table([[3, 0, 1], [3, 2, 3]])
assert batch.shape == (2, 3, 4)
batch.sum().backward()
assert table.weight.grad[3].tolist() == [3, 3, 3, 3]
assert table.weight.grad[0].tolist() == [0, 0, 0, 0]
```

Indices must be exact integers. The host computes offsets from shapes, slices and strides. The [Rattle routing kernels](../routing/src/lib.rt) check each read and accumulate repeated contributions in input order. A slice or permutation materializes a new contiguous value. It does not alias mutable storage. Maxima select the earliest tied position for both values and gradients. `argmax` returns detached binary64 indices.

## Scope and limits

Operations build a graph lazily. A read materializes its result. Backward lowers the reachable graph and its seed to one [GRF1 request](../examples/graph/README.md). A step sends all parameters with gradients as one OPT1 request. This design pays a process startup and serialization cost. In particular, the [dense MNIST timings](../benchmark/mnist/README.md) do not measure this custom loop.

The Rattle programs check the binary64 formulas, shared-edge accumulation and optimizer arithmetic for the bytes supplied. The Python graph builder, layer definitions, choice of edges, initialization, dropout masks, class encoding, offset planning, selection of optimizer coefficients and transfer between requests remain host operations. The runtime checks row maxima and their indices. Python combines row and column results for a flat `argmax`. A signed graph snapshot authenticates saved state. It does not prove the history of the Python loop. The [proof boundary](verification.md#trust-boundary) applies on success.

Each evaluation supports up to 4,096 nodes and 16,777,216 total primal elements. Each logical dimension is 1 through 4,096. The contiguous storage for each node must also fit an exact two-dimensional factorization with both dimensions at most 4,096. Empty tensors, non-finite values and values outside ±2⁵⁰⁰ are rejected. This is a first-order CPU interface. Higher-order differentiation, in-place tensor arithmetic, GPU devices and mixed precision are outside this API.

Run `python3 -B check/graph.py` for raw frame and finite-difference tests, `python3 -B check/graph_api.py` for API behavior and `python3 -B check/graph_torch.py` with PyTorch installed for a matched CPU comparison. The last test shares exact initial weights and data. It checks predictions, losses, input and parameter gradients, retained gradients, parameters and moment buffers over 48 residual updates, including a branch that skips updates. On PyTorch 2.16.0+cpu the largest absolute difference across 191,416 values was 1.78 × 10⁻¹⁵. Boros also reproduced the next update byte for byte after a state-dictionary reload. [The layout suite](../check/layout_torch.py) checks broadcasting, batched products, embeddings, permutations, repeated indices, ties and reductions through rank eight.
