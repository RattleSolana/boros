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

with b.session():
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

## Reuse a worker

`with b.session():` starts a [checked graph worker](../examples/graph_session/README.md) on the first evaluation. It checks the executable once at startup and keeps it open for subsequent forward, backward, optimizer, training and replay calls, including `optimizer.run`, `GraphRun.load` and `GraphRun.verify`. This is particularly useful for small batches. The default outside the block is a new process per evaluation.

Each call sends its own input tensors and graph. The worker keeps no model state between requests. Training records produced inside and outside a session can be replayed in either mode. A rejected call raises an error and closes the worker. A later request starts a new checked process. Any updates you completed before the failure still stand. To commit a group of updates together and retain a replayable record, use [`optimizer.run`](#replay-custom-training).

## Use two CPU cores

```python
import boros as b

b.manual_seed(34)
x = b.randn(256, 384)
w = b.nn.Parameter(b.randn(384, 128))
opt = b.optim.SGD([w], lr=.0001)
with b.session(threads=2):
    assert b.get_num_threads() == 2
    run = opt.run((x @ w).square().mean(), repeat=3)
assert b.get_num_threads() == 1
assert run.verify()  # Replay on the default serial worker.
```

A two-thread session can divide a 2-D matrix product and its two gradient products by output row. No scalar dot product is split. The [checked implementation](../rattle/parallel/src/rows.rt) preserves the order and rounding of every multiply and add. It uses one thread for small products, short dots and shapes where splitting would disable tiling.

The default is one thread. `b.get_num_threads()` reports the session budget. Nested sessions inherit it and cannot change it. This setting applies to eligible matrix products in graph calls and recorded runs. Stacked batched products and `Sequential.fit` use separate paths. Timings include communication and can scale differently from the kernel. See [the two-core comparison](../benchmark/graph/README.md#one-and-two-core-products).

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
| Construction | `arange`, `tensor`, `as_tensor`, `full`, `zeros`, `ones`, `zeros_like`, `ones_like`, `rand`, `randn`, `manual_seed` |
| [Initialization](initialization.md) | `Module.apply`, `nn.init` for constant, uniform, normal, Xavier, Kaiming, identity and grouped Dirac weights |
| Shapes | Up to eight axes. `reshape`, `view`, `transpose`, `permute`, `T`, `squeeze`, `unsqueeze`, `flatten`, `expand`, `split`, `chunk`, `unbind`, `repeat_interleave` and singleton broadcasting |
| Indexing | Integers, slices, ellipses, new axes and row lists. `index_select`, `gather`, `scatter_add`, `cat`, `stack` |
| Arithmetic | `+`, `-`, `*`, `/`, `@`, `bmm`, square, integer powers from −64 to 64, `clamp`, `sqrt`, `exp`, `log` |
| Masks | `Mask`, `dtype=b.bool`, `eq`, `ne`, ordered comparisons, boolean indexing, `tril`, `triu`, `where`, `masked_fill` |
| [Recurrent networks](recurrent.md) | `RNN`, `GRU`, `LSTM` and their cells, including bidirectional stacks and LSTM projections |
| Attention | `nn.functional.scaled_dot_product_attention`, `MultiheadAttention`, `TransformerEncoderLayer`, `TransformerDecoderLayer`, `TransformerEncoder`, `TransformerDecoder`, `Transformer` |
| [Signals](conv1d.md) | `Conv1d`, `MaxPool1d`, `AvgPool1d`, `AdaptiveAvgPool1d` |
| Images | `Conv2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`, `Unfold`, `Fold` |
| Layers | `Linear`, `Embedding`, `LayerNorm` and `RMSNorm` over trailing axes, `BatchNorm1d`, `BatchNorm2d`, `GroupNorm`, `Dropout`, `Flatten`, `Identity`, `ReLU`, `Tanh`, `Sigmoid`, `SiLU`, tanh-approximate `GELU`, `Softmax`, `LogSoftmax` |
| Losses | `MSELoss`, [`L1Loss`, `SmoothL1Loss`, `HuberLoss`](#fit-a-line-with-an-outlier), `NLLLoss`, `BCEWithLogitsLoss`, `CrossEntropyLoss` with indices or dense targets and optional label smoothing. Reductions are `mean`, `sum` and `none` |
| Optimizers | `optim.SGD` with optional momentum, `optim.Adam`, `optim.AdamW`. Pass parameters directly or call `settings.bind(parameters)`. Use [parameter groups](parameter-groups.md) for separate rates and AdamW decay. Advance all rates with a [learning-rate schedule](schedules.md) |
| Reductions | `sum`, `mean`, `var`, `var_mean`, `std`, `std_mean`, `max`, `min`, `amax`, `amin`, `logsumexp` |
| Output | `item()`, `tolist()`, `argmax()`, `argmin()`. Optional `numpy()` and `from_numpy()` copy numeric tensors and boolean masks |

`nn.Linear(k, n)` stores its weight as `(n, k)` and its bias as `(n,)`. This follows the convention used by [PyTorch Linear](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html). The compact dense trainer stores the transposed weights. `state_dict()` produces detached snapshots. For an in-memory restart, restore both dictionaries with `load_state_dict()`. For transport, [save a training snapshot](weights.md#resume-between-updates) with optimizer state and the Boros random generator. Plain SafeTensors files exchange weights with PyTorch and Candle.

`b.from_numpy(array)` copies a real numeric array into an independent binary64 leaf. Use `b.tensor(array, requires_grad=True)` for a trainable input. Plain NumPy arrays can be strided, reversed or non-native-endian. Boros checks the shape before copying and rejects nonfinite or out-of-range values in the copy. Boolean arrays become detached masks. `x.numpy()` makes a writable copy in the other direction. Changes to either copy never modify the original.

## Select values during training

A comparison can change after every update. This example builds the loss once. The parameter crosses zero on each step, so the selected branch alternates.

```python
import boros as b

p = b.nn.Parameter(.25)
optimizer = b.optim.SGD([p], lr=.5)
loss = b.where(p < 0, -p, p)
run = optimizer.run(loss, repeat=3)
assert run.losses == (.25, .25, .25)
assert p.item() == -.25
assert run.verify()
```

`b.where(condition, x, y)` and `x.where(condition, y)` broadcast all three shapes. Use `x.masked_fill(condition, value)` for a scalar replacement where the mask is true. Both branches are evaluated, so each must produce valid finite values. The gradient follows the selected values. A parameter used only for a condition receives no gradient or optimizer update from that use.

Use `x.eq(y)`, `x.ne(y)`, `<`, `<=`, `>` or `>=` to compare numeric tensors. Combine masks with `&`, `|` and `~`. Comparisons on tracked expressions, fixed-shape mask views, `where`, `masked_fill` and attention masks are reevaluated inside a recorded run. Explicitly detached values and `no_grad` operations take snapshots of live inputs. Reading a mask in Python returns the current values without changing the expression. Boolean indexing such as `x[mask]` fixes the selected positions at construction time. After a separate parameter update, build a new loss before calling backward again.

## Work with repeated indices

```python
table = nn.Embedding(5, 4, padding_idx=0)
batch = table([[3, 0, 1], [3, 2, 3]])
assert batch.shape == (2, 3, 4)
batch.sum().backward()
assert table.weight.grad[3].tolist() == [3, 3, 3, 3]
assert table.weight.grad[0].tolist() == [0, 0, 0, 0]
```

An embedding lookup reads the current padding row on every step of `optimizer.run` and contributes zero gradient to that row. Weight decay and other uses of the table can still change it.

Indices must be exact integers. The host computes offsets from shapes, slices and strides. The [Rattle routing kernels](../rattle/routing/src/lib.rt) check each read and accumulate repeated contributions in input order. A slice or permutation materializes a new contiguous value. It does not alias mutable storage. `x.clamp(min, max)` passes the gradient through when the input equals either bound. The bounds are checked again on every step of `optimizer.run`. `argmax` and `argmin` return detached binary64 indices.

### Reduce a tensor

```python
import boros as b

x = b.tensor([[2., 1., 1.], [3., 4., 5.]], requires_grad=True)
assert x.min(dim=1).indices.tolist() == [1., 0.]
x.amin(dim=1).sum().backward()
assert x.grad.tolist() == [[0., .5, .5], [1., 0., 0.]]

spread, mean = b.std_mean(x, dim=1, correction=0)
assert spread.shape == mean.shape == (2,)
assert b.logsumexp(x, dim=(0, 1)).shape == ()
```

`max` and `min(dim=...)` send the gradient to the first tied element. For equal shares at ties, use `amax`, `amin` or the all-element `min()`. The new reductions also have top-level functions, including `b.var_mean` and `b.std`. A dimension tuple selects multiple axes. An empty tuple selects all axes. `logsumexp` needs a dimension or tuple.

Variance and standard deviation accept an integer `correction` from zero through one less than the sample count. The default is 1. The paired reductions center and scale the input before accumulating moments. Their last bits may differ from calling `var` and `mean` separately. Standard deviation has zero gradient for a constant slice. Intermediate results must still fit the checked binary64 domain. See the [comparison cases](../check/reductions_torch.py).

## Train in batches

```python
from boros.utils.data import DataLoader, TensorDataset

images = b.randn(23, 1, 8, 8)
labels = b.tensor([i % 10 for i in range(23)])
loader = DataLoader(TensorDataset(images, labels), batch_size=8, shuffle=True, seed=234)
net = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Flatten(), nn.Linear(64, 10))
optimizer = b.optim.AdamW(net.parameters(), lr=0.001)
for x, y in loader:
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(net(x), y)
    loss.backward()
    optimizer.step()
```

Each new iterator advances the epoch. To reconstruct a saved position directly, call `loader.iter_epoch(epoch, start_batch=offset)` with zero-based indices. Save the next cursor with [the training snapshot](weights.md#resume-between-updates) and keep the same dataset, batch size, seed and `drop_last` setting. Iterating from a cursor does not advance the automatic counter. The single-process loader also accepts custom datasets with `__len__` and `__getitem__`, a custom `collate_fn`, `Subset` and integer-length `random_split`.

For larger datasets use `ArrayDataset`. This example reads a batch of 128 images from 60,000 rows. The same loader accepts memory-mapped `.npy` arrays opened with `np.load(path, mmap_mode="r")`.

```python
import numpy as np
from boros.utils.data import ArrayDataset, DataLoader

images = np.zeros((60_000, 1, 28, 28), dtype=np.uint8)
labels = np.arange(len(images)) % 10
loader = DataLoader(ArrayDataset(images, labels), batch_size=128, shuffle=True, seed=7)
x, y = next(iter(loader))
assert x.shape == (128, 1, 28, 28) and y.shape == (128,)
```

`ArrayDataset` borrows plain NumPy arrays, memory maps or memory views. Each batch is an independent copy. Numeric values become binary64 without scaling. Boolean arrays become masks. The batch must fit the tensor limits. The loader checks the selected values as it reads them. Keep source values fixed between reads to reproduce a run. Shuffling keeps an index per sample in memory. For custom datasets the default collator also stacks matching real arrays and masks.

The [Optdigits CNN](../examples/cnn/README.md) uses (batch, channels, height, width) images and (output channels, input channels per group, height, width) filters. `Conv2d` accepts stride, dilation, groups and the padding modes `zeros`, `reflect`, `replicate` and `circular`. Nonzero modes materialize the padded axes, which must fit 4,096. `padding="same"` requires unit stride. Filter and pooling windows support up to 4,096 elements per row. Convolution materializes patches, so the total graph limit can require smaller batches. `MaxPool2d` ignores padding and returns the first tied pixel. Its optional indices are detached offsets within the channel. `BatchNorm1d` and `BatchNorm2d` use population variance for training and update the running variance with the sample correction. Use `model.eval()` for inference.

## Attend to a sequence

```python
from boros.nn import functional as F

q = b.randn(2, 4, 16, 8, requires_grad=True)
k = b.randn(2, 2, 16, 8, requires_grad=True)
v = b.randn(2, 2, 16, 8, requires_grad=True)
context = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
assert context.shape == (2, 4, 16, 8)
context.square().mean().backward()
```

The final two axes hold sequence positions and features. The head axis precedes them. Grouped-query attention repeats key and value heads in adjacent groups. The query head count must be a multiple of the key head count. Default scaling divides by the square root of the query width. Pass `scale=` to override it. Always pass `dropout_p=0` during evaluation.

For explicit visibility, replace `is_causal=True` with `attn_mask=b.ones(16, 16, dtype=b.bool).tril()`. A boolean `True` **includes** a position in this function. Numeric masks add a finite bias to the scores. Boolean masks have no gradient. Comparisons can still change on each step. The [masked softmax](../rattle/attention/specs/Lib.antt) excludes hidden values from the maximum and normalization. A row with no visible keys has zero output and zero score gradient. PyTorch comparisons cover dense, causal, grouped, broadcast and masked inputs, including gradients of numeric biases.

The [batch product benchmark](../benchmark/graph/README.md) compares the old per-head graph, the grouped graph and PyTorch on one CPU. It includes the cost of exchanging input and gradient bytes with the executable.

### Multi-head attention and Transformers

`nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)` expects `(batch, positions, features)` arrays and returns `(output, weights)`. The default layout is `(positions, batch, features)`. Self-attention uses the same input for the query, key and value. Cross-attention allows different key and value widths. Set `need_weights=False` to omit the weights, or `average_attn_weights=False` for a map per head.

In `MultiheadAttention` and the Transformer modules, boolean `True` **blocks** a position. This is the opposite convention to the functional attention call above. Use a `(query_length, source_length)` attention mask or one per batch and head. A key padding mask has shape `(batch, source_length)`. `nn.Transformer.generate_square_subsequent_mask(n)` returns a boolean upper triangle. An attention width must be divisible by the number of heads and at most 1,365 so its three packed projections fit.

```python
layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.05, batch_first=True)
encoder = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(32))
encoded = encoder(b.randn(3, 12, 32), is_causal=True)
assert encoded.shape == (3, 12, 32)
```

The [sequence example](../examples/sequence/README.md) learns token and position embeddings, uses causal attention, clips the global gradient norm and generates held-out answers one token at a time. `nn.TransformerDecoder` adds attention to encoder memory. `nn.Transformer` combines both stacks and expects embedded inputs. Each layer accepts ReLU or a callable activation such as `nn.GELU(approximate="tanh")`. Nested tensors are unsupported.

For token or image labels pass logits shaped `(N,C,...)` and class indices shaped `(N,...)` to `nn.CrossEntropyLoss`. Numeric class weights and label smoothing are optional. `ignore_index` excludes positions from the loss and the denominator. An empty mean is rejected. `nn.NLLLoss` takes log probabilities. Apply `nn.utils.clip_grad_norm_(model.parameters(), 1.0)` after backward and before the update for global clipping. It returns the original norm. L1, L2 and infinity norms are supported.

## Normalize a sequence

`nn.RMSNorm(64)` divides each length-64 vector by the square root of its mean square plus epsilon, then applies a learned scale. The default epsilon is binary64 machine epsilon (2⁻⁵²). To reuse weights from another model, match its epsilon explicitly. Set `elementwise_affine=False` to omit the scale. The functional equivalent is `nn.functional.rms_norm(x, (64,), weight, eps)`.

```python
import boros as b

x = b.randn(4, 16, 64, requires_grad=True)
norm = b.nn.RMSNorm(64, eps=1e-6)
out = norm(x)
out.mean().backward()
assert x.grad.shape == x.shape
assert norm.weight.grad.shape == (64,)
```

A tuple such as `(16, 64)` normalizes both trailing axes together and uses a weight of that shape. The checked graph rejects divisions by zero and out-of-range intermediate values, including an excessive sum of squares.

## Fit a line with an outlier

`nn.L1Loss` uses absolute error and a zero derivative at a perfect prediction. `nn.HuberLoss(delta=d)` uses half the squared error up to a positive threshold `d`, then grows linearly with slope magnitude `d`. For positive `beta`, `nn.SmoothL1Loss(beta=beta)` divides the Huber loss at that threshold by `beta`. Its outer slope has magnitude one. A zero `beta` gives L1.

This example fits 21 noisy observations of `1.8*x - 0.7`. The last observation has an extra 24 added to its target.

```python
import boros as b
from boros import nn

x = b.arange(-10, 11) / 4
y = b.tensor([1.8*(i/4) - .7 + .02*(i%5-2) + (24 if i == 10 else 0)
              for i in range(-10, 11)])

def fit(loss):
    w = b.tensor(0., requires_grad=True)
    c = b.tensor(0., requires_grad=True)
    opt = b.optim.SGD([w, c], lr=.15)
    run = opt.run(loss(w*x + c, y), repeat=80)
    assert run.verify()
    return round(w.item(), 4), round(c.item(), 4)

print(fit(nn.HuberLoss(delta=.5)))
print(fit(nn.MSELoss()))
```

After 80 updates Huber gives a slope of 1.8364 and an intercept of −0.6704. MSE gives 3.0488 and 0.4410 on these same observations. Both runs start at zero.

The functions `nn.functional.l1_loss`, `smooth_l1_loss` and `huber_loss` accept `reduction="none"`, `"sum"` or `"mean"` (default). Both input and target can receive gradients. Different compatible shapes broadcast with a warning. Run `check/robust.py` for boundary and replay checks or `check/robust_torch.py` for a CPU comparison with PyTorch.

## Replay custom training

With `optimizer.run`, Rattle computes a new scalar loss, backward pass and optimizer update for each graph in one request. The current parameters replace the original leaves on **every step**. Repeating a loss expression trains on the same batch with fresh weights.

```python
import boros as b

p = b.tensor(3.0, requires_grad=True)
trainer = b.optim.SGD([p], lr=0.25)
run = trainer.run(p*p, repeat=2)
assert run.losses == (9.0, 2.25) and p.item() == 0.75
assert run.verify()
head = run.save("two.bgraph")

# A receiver can independently supply the starting parameters and objectives.
q = b.tensor(3.0, requires_grad=True)
receiver = b.optim.SGD([q], lr=0.25)
claim = b.GraphRun.load("two.bgraph", expect=head)
receiver.run(q*q, repeat=2, verify=claim)
assert q.item() == 0.75
```

Use `repeat=n` for one scalar loss over a fixed batch. The [GTR2 request](../examples/graph_train/README.md) stores the graph and its constants once, with separate update rules for each step. Rattle recomputes the forward and backward passes with fresh parameters. This also repeats any dropout mask. For fresh masks, create a new expression per step.

For different mini-batches, pass an iterable. The loss can include a regularizer, branches and repeated parameters. A run accepts a single differentiable scalar expression or up to 65,535 of them, all with the same participating optimizer leaves. This uses the original GTR1 format. Verify with the same schedule format used to produce the record. Split at changes in participation, optimizer settings or learning rate. Parameters absent from the whole run stay untouched. Participating leaves ignore any old gradients and clear them on success. Intermediate gradients are private to the Rattle process. Use `backward()` and `step()` when you want to inspect or edit them.

```python
losses = (nn.functional.cross_entropy(net(x), y) for x, y in batches)
run = optimizer.run(losses, max_grad_norm=1.0)
```

`max_grad_norm` enables global L2 clipping after each backward pass. The norm uses a row-major sum of squares within each gradient, then sums those scalars in optimizer order. The multiplier is `min(1, max_grad_norm / (norm + 1e-6))`. Omit this argument to disable clipping.

**Use symbolic objectives.** Python builds the whole schedule before the first update. Explicit masks, dropout draws and detached constants are fixed when each expression is built. [Comparisons](#select-values-during-training) can follow the changing parameters. Python reads such as `.item()`, data-dependent control flow and running-buffer updates during construction see the initial model. Use separate calls when these must see each new state. Boros commits parameters and slots only after a successful request and any required replay. Python side effects and random draws during graph construction are outside this transaction.

**Keep traces private.** A `.bgraph` contains initial weights, optimizer buffers, training data, targets, masks and the complete numerical schedule. The request, claim and replay header must fit in 512 MiB together. Use small groups for larger models. `save(path, sign_with=key_dir)` signs the record with the [same signing tools](weights.md) as checkpoints. For signed traces, supply the trusted public key file as `owner` and an independent file digest as `expect` when loading.

`GraphRun.load` checks the file and replays its arithmetic. A self-consistent run can use the wrong data. Pin an independently known `request_sha256` or reconstruct the expected run as in the example. The [Transformer experiment](../examples/graph_train/README.md) shows how to check an edited result without the original answer. Use [`save_checkpoint`](weights.md) to preserve Python module modes, buffers and random state for later training.

## Scope and limits

Operations build a graph lazily. A read materializes its result. Backward lowers the reachable graph and its seed to one [GRF1 request](../examples/graph/README.md). A step sends all parameters with gradients as one OPT1 request. For graph requests up to 16 MiB the Linux host uses anonymous memory files and process-descriptor waits where available. Larger requests use pipes. Both paths enforce a 300-second timeout and require a clean exit. Process startup and serialization still contribute to runtime. In particular, the [dense MNIST timings](../benchmark/mnist/README.md) do not measure this custom loop.

The Rattle programs check the binary64 formulas, shared-edge accumulation and optimizer arithmetic for the bytes supplied. The Python graph builder, layer definitions, choice of edges, initialization, dropout masks, class encoding, offset planning, selection of optimizer coefficients and transfer between requests remain host operations. The runtime checks row maxima and their indices. Python combines row and column results for a flat `argmax`. A signed graph snapshot authenticates saved state. It does not prove the history of the Python loop. The [proof boundary](verification.md#trust-boundary) applies on success.

Each evaluation supports up to 4,096 nodes and 16,777,216 total primal elements. Each logical dimension is 1 through 4,096. The contiguous storage for each node must also fit an exact two-dimensional factorization with both dimensions at most 4,096. Empty tensors, non-finite values and values outside ±2⁵⁰⁰ are rejected. This is a first-order CPU interface. Higher-order differentiation, in-place tensor arithmetic, GPU devices and mixed precision are outside this API.

Run `python3 -B check/graph.py` for raw frame and finite-difference tests, `python3 -B check/graph_api.py` for API behavior and `python3 -B check/graph_torch.py` with PyTorch installed for a matched CPU comparison. The last test shares exact initial weights and data. It checks predictions, losses, input and parameter gradients, retained gradients, parameters and moment buffers over 48 residual updates, including a branch that skips updates. On PyTorch 2.16.0+cpu the largest absolute difference across 191,416 values was 1.78 × 10⁻¹⁵. Boros also reproduced the next update byte for byte after a state-dictionary reload. [The layout suite](../check/layout_torch.py) checks broadcasting, batched products, embeddings, permutations, repeated indices, ties and reductions through rank eight.
