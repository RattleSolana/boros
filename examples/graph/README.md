# Differentiate a graph in Rattle

For the [Python training API](../../docs/autograd.md), try [spirals.py](spirals.py). It trains a network with a shared layer. For a single checked execution across multiple steps, try [graph training and replay](../graph_train/README.md).

A single `graph` process interprets a topologically ordered dataflow graph, optionally propagates one vector-Jacobian product, and writes the requested values. A second request can update a list of parameters and optimizer buffers. Both paths use the [same checked executable](verdict.sha256). For a training loop, [reuse a checked worker](../graph_session/README.md) across requests.

For example, take `x = 3`, `z = x * x` and an upstream derivative of −2. Each use of x contributes −6. Losing either edge is a bug, even though the forward result is still 9.

```python
import struct
import subprocess

request = (
    struct.pack("<4sHBB", b"GRF1", 2, 1, 0)
    + struct.pack("<BB4Hd", 0, 3, 0, 0, 1, 1, 3)    # x, return value and gradient
    + struct.pack("<BB4Hd", 3, 1, 0, 0, 1, 1, -2)   # x * x, then seed
)
raw = subprocess.check_output(["bazel-bin/examples/graph/graph"], input=request)
assert struct.unpack("<3d", raw) == (3.0, -12.0, 9.0)
```

From a checkout linked to the pinned compiler, run `bazel build --jobs=1 --lockfile_mode=error //examples/graph` and `python3 -B check/graph.py`. The test uses independent forward functions and centered finite differences, including non-scalar seeds. It also checks signed zero, shared edges, optimizer corrections, malformed frames and failed transfers.

## What is checked

The [whole-program contract](specs/Lib.antt) binds a successful run to the bytes on stdin through EOF and all bytes written to stdout. The [reader](../../rattle/graph_packet/specs/Lib.antt) binds each header and input to the nodes computed so far. The [reverse recurrence](../../rattle/tape/specs/Lib.antt) visits nodes in descending order. Each active operand receives its contribution, left before right. An absent cotangent differs from a real tensor of zeros. The [formulas](../../rattle/graph_math/specs/Lib.antt) fix the order of the floating-point operations.

These theorems establish execution of specified forward and backward algorithms. They do not prove a calculus identity for every real-valued function or differentiate the effects of floating-point rounding. The host chooses the graph, inputs, gradient seed, parameters and optimizer coefficients. It is also responsible for linking a training step to the gradients it obtained. See the [trust boundary](../../docs/verification.md#trust-boundary).

## GRF1 graph

All multi-byte fields are little-endian. Dimensions are 1 through 4,096. Each tensor occupies a row-major matrix of binary64 numbers. Scalar storage is 1 × 1. The runtime rejects non-finite tensors, values outside the Boros bounds and invalid intermediate results.

1. Write `<4sHBB>` with magic `GRF1`, node count (1–4,096), reverse flag (0 or 1) and a zero reserved byte.
2. For each node write `<BB4H>` with the opcode, output flags, left and right indices, rows and columns. Indices start at zero and refer to earlier nodes. A unary node repeats the left index. A leaf uses two zero indices and includes its data immediately after the header. Gather and scatter-add supply an index map after the header. There is a limit of 16,777,216 elements across all primal nodes.
3. In reverse mode append a seed of the same shape as the final node. There are no trailing bytes.
4. Read selected buffers in node order, value first and gradient second. Output flag bit 0 selects the value. Bit 1 selects the gradient and requires a path to the final node and reverse mode. Other bits are reserved.

| Code | Operation |
|---|---|
| 0 | Leaf |
| 1, 2, 3, 4, 5 | Add, subtract, multiply, matrix multiply, divide |
| 6, 7, 8, 9 | ReLU, transpose, reshape, sum all elements |
| 10, 11 | Broadcast a single row, sum down the rows |
| 12, 13 | Row softmax, row log-softmax |
| 14, 15, 16 | Exponential, natural logarithm, square root |
| 17, 18, 19 | Tanh, sigmoid, negation |
| 20, 21 | Gather, scatter-add |
| 22 | Concatenate both inputs in flat order, then reshape |
| 23, 24 | Maximum value and first maximum index per row |
| 25 | Multiply corresponding stacked matrices |
| 26 | Row softmax over positive entries of a detached mask |
| 27 | Stop gradient. Copy the live input without a reverse edge |
| 28, 29 | Read contiguous row windows, spread and sum row windows |
| 30, 31 | Elementwise less-than, equality, yielding detached zeros and ones |
| 32 | Pass the left value when the right flag is one, otherwise emit negative zero |
| 34, 35 | Repeat each input element across a row, sum each input row |
| 36 | Broadcast one scalar to the output shape |

Opcodes 30 and 31 require equal-shaped operands. They reject output gradient requests. Opcode 32 requires a detached flag matrix of the same shape, containing only zeros or ones. Only its left operand receives a gradient. Two complementary gates can be added without losing the sign of a selected zero. The internal pullback uses positive zero on inactive positions. Opcode 33 is reserved and rejected on the wire.

Opcode 34 requires one input element for each output row. Opcode 35 requires one output element for each input row. It sums left to right from positive zero. Their pullbacks exchange those roles. Opcode 36 accepts a single input element. Its pullback sums the seed in row-major order. These three opcodes require no index payload.

For opcode 25, stack the rows of all left planes to make a `(B*M, K)` matrix and all right planes to make a `(B*K, N)` matrix. The result has shape `(B*M, N)`. Both stacked heights must be divisible by the inferred batch count `B = right.rows / left.cols`. The right height must also divide exactly by the inner extent. Each plane uses its own operands and cotangents.

Opcodes 28 and 29 carry two little-endian u32 words `(base, stride)` in element units. Opcode 28 copies each output row `r` from the flat input starting at `base + r * stride`. Opcode 29 adds each input row `r` to a zero-filled output at that offset. The base and stride are at most 16,777,216. Every window must fit. Zero stride and overlapping rows are valid. Contributions arrive in row-major order. The reverse operation interchanges 28 and 29. The Python builder also accepts older assignments by regenerating explicit offsets for these operations before comparing all the request bytes.

Opcode 27 keeps the input shape and rejects a request for its own gradient. This lets an embedding lookup read the current padding row even when another use of the weight updates that row.

Opcode 26 takes equal-shaped scores and flags. A flag greater than zero includes that entry in the maximum and normalization. The remaining probabilities are zero. A completely hidden row returns all zeros. The right operand must have no requested gradient in its ancestry. The left pullback uses the returned probabilities in the ordinary softmax formula.

For a gather, supply one little-endian u32 source offset per output element. For a scatter-add, supply one destination offset per input element. Offsets start at zero in row-major order. The reserved offset `0xffffffff` yields positive zero in a gather and discards a contribution in a scatter. All other offsets must be in bounds. [The scatter recurrence](../../rattle/routing/specs/Lib.antt) starts from positive zero and adds in source order. Backward exchanges gather and scatter. The maximum pullback sends the gradient to the first winning column. Indices are discrete and cannot request gradients.

Elementwise operands must have equal physical shapes. Broadcasting and axis changes use explicit nodes. A singular pullback such as square root at zero can reject a reverse request even when the forward evaluation succeeds.

## OPT1 optimizer step

Use `<4sHBB>` with magic `OPT1`, parameter count (1–4,096), number of slots (0 for SGD, 1 for momentum, 2 for Adam or AdamW), and zero. Each parameter has a `<HH8d>` header with rows, columns, learning rate, gradient scale, first and second coefficients, epsilon, decoupled weight decay, and the two bias-correction divisors. Plain SGD folds the scale into the learning rate.

Append the value, each slot in order, then the gradient. All have the stated shape. The output contains the new values and slots in the same order, with no headers. Omitting a parameter leaves it untouched. The [optimizer contract](../../rattle/optim_packet/specs/Lib.antt) binds the updates and their encoding to each parameter's supplied coefficients.

Both formats have a 512 MiB request limit. Consume output only on exit status 0. Status 1 indicates a rejected request or numerical result and 2 indicates an I/O failure. Callers should apply their own resource limits when processing untrusted data.
