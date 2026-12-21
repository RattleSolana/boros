# CPU API

[Use the Python and command-line interfaces](runtime.md) to fit a model from rows or CSV, save and restore a `.bnet` checkpoint, inspect predictions and replay training. The Rattle interfaces below let you embed Boros in a proof-enabled crate.

Use [`classification::labels` and `classification::correct`](../examples/classify_net/README.md) for verified label selection and match counts on a batch of raw scores. The [Python guide](runtime.md#check-class-labels) shows the checked route from saved models.

## Proof-enabled `boros` interface

Use `boros::{Tensor, Linear}` in a Rattle crate that depends on [`//rattle/boros`](../rattle/boros/BUILD.bazel). Start with the [complete workflow](../examples/workflow/src/main.rt) and its [Bazel target](../examples/workflow/BUILD.bazel). The [public contracts](../rattle/boros/src/lib.rt) use [AnTT models](../rattle/boros/specs/Lib.antt) for the dimensions and values. Private buffers carry an invariant covering shape, exact length and the numerical domain.

| Method | Result |
| --- | --- |
| `Tensor::cpu(xs, rows, cols)` | Copies a validated row-major slice into `Option<Tensor>` |
| `Tensor::from_vec(xs, rows, cols)` | Validates and adopts an owned buffer without copying its entries |
| `Tensor::full(rows, cols, value)` | Returns a constant tensor or `None` |
| `rows()`, `cols()`, `values()` | Dimensions and a borrowed slice |
| `reshape(rows, cols)` | Consumes the tensor and reuses its buffer if the size matches |
| `transpose()`, `relu()`, `sum()` | Owned transpose, elementwise ReLU or scalar left fold |
| `broadcast_rows(m)` | Repeats a single row *m* times |
| `add(&y)`, `sub(&y)`, `mul(&y)` | Same-shape elementwise arithmetic |
| `matmul(&y)`, `dot(&y)` | Matrix product with grouped columns or scalar product of equal-length vectors |
| `squared_error(&y)`, `sgd(&grad, rate)` | Scalar sum of squares or a new parameter tensor |
| `Linear::new(weight, bias)`, `Linear::zeros(k, n)` | Validated layer with k inputs and n outputs |
| `weight()`, `bias()` | Borrowed parameter tensors |
| `forward(&x)`, `fit(&x, &y, rate, steps)` | A prediction or a new fitted model. The receiver remains unchanged |
| `to_bytes()`, `Linear::from_bytes(&bytes)` | Exact in-memory encoding or validated decoding |
| `check_transition(&x, &y, rate, steps, &bytes)` | Replay from this layer and compare the complete resulting checkpoint with the claim |

Fallible operations return `Option`. `None` reports an inadmissible shape, value, intermediate result or checkpoint. Each dimension ranges from 0 through 4,096 and a tensor has exactly `rows * cols` binary64 values. Arithmetic returning a tensor checks that its output stays within 2^500 in absolute magnitude. Scalar sums and dots may be larger. The general tensor SGD rate is in [0, 2^500].

For Linear, supply an m×k input, k×n weights, a 1×n bias and m×n targets. The BOROSLN1 format limits k and n to 64 with n ≥ 1. The model and training data have a tighter magnitude bound of 2^200. Rates for `fit` lie in [0, 2^200]. Training checks every prefix of the [full-batch recurrence](#train-and-resume), even when a later cancellation would bring the values back into range. Invalid updates never return a partially updated model. A valid model always has a byte representation. See [checkpoints](#checkpoints) for the layout.

## Proof-enabled gradients

The [backward API](../examples/pullback/README.md) takes the original forward operands and the incoming gradient. `linear` returns input, weight and bias gradients. `relu` selects the zero slope at zero. `mlp_step` computes the full two-layer update before returning either layer. The [contracts](../rattle/backward/src/lib.rt) specify binary64 operations and rejection conditions.

## Ordered mini-batches and parallel output groups

- [`sequential`](../examples/sequential_fit/README.md) trains a dense network with 1–64 layers. `forward` takes a slice of Linear layers, `step` returns all updated layers together, and `fit` applies a nonempty slice of `Batch` values in order. Each batch has its own rate. `check_transition` compares every byte of the concatenated final layers.
- [`parallel`](../examples/threads/README.md) applies `matmul`, `forward` or `fit` to two independent output blocks sharing immutable inputs. It returns an ordered pair, or `None` if either computation fails. For one full matrix, interleave blocks by row. A pair can hold 128 output columns in total.

## Momentum SGD

[`momentum::Momentum`](../examples/momentum_fit/README.md) owns a Linear layer, its velocity, an update count, a rate and a momentum coefficient. `step` and `fit` return a new state. `apply` accepts a typed gradient. `momentum::mlp_step` updates two synchronized states from one Linear → ReLU → Linear pass. Preserve both states together when continuing a network.

`to_bytes` and `from_bytes` use the [BOROSMO1 format](../examples/momentum_fit/README.md#checkpoint-layout). `check_fit` verifies a proposed final state against every byte from a specified starting state and batch, including velocity. An ordinary BOROSLN1 file holds parameters alone.

## Experimental `nn` interface

The remaining examples use [`nn`](../rattle/nn/src/lib.rt), built with proofs disabled in the Rattle Rust dialect. It offers descriptive errors, disk I/O and autodiff. Its `try_` names and legacy constructors have different signatures from `boros`. Read the [verification boundary](verification.md) before using them.

### Tensor operations

`Tensor` owns a contiguous row-major buffer of binary64 values. The element at row *i*, column *j* has index `i * cols + j`. Both dimensions range from 0 through 64. The only device is `Device::Cpu`. The constructor copies its input. Cloning a tensor copies its buffer. Accessors `rows()`, `cols()`, `device()` and `values()` borrow the tensor. Operations produce new values.

```rust
use nn::{ModelError, Tensor};

fn product() -> Result<Tensor, ModelError> {
    let x = Tensor::try_cpu(&[1.0, 2.0, 3.0, 4.0], 2, 2)?;
    let w = Tensor::try_cpu(&[2.0, -1.0], 2, 1)?;
    x.try_matmul(&w)  // shape (2, 1), values [0, 2]
}
```

| Operation | Shape or behavior |
| --- | --- |
| `Tensor::try_cpu(values, rows, cols)` | Requires exactly `rows * cols` values |
| `Tensor::try_full(rows, cols, value)` | Constant buffer, including empty shapes |
| `x.try_add(&y)`, `try_sub`, `try_mul` | Same shape, element by element |
| `x.try_relu()` | Negative values become positive zero. Both input zero signs are preserved |
| `x.try_transpose()` | Owned copy with the axes exchanged |
| `x.try_broadcast_rows(m)` | A 1×n row repeated *m* times |
| `x.try_sum_rows()` | Column sums, shape 1×n |
| `x.try_matmul(&y)` | m×k times k×n gives m×n. For k = 0 all entries are positive zero |
| `x.try_matmul_wide(&y)` | AVX2 groups in `linalg` with the same shape and domain checks. The `nn` wrapper is experimental |
| `x.try_dot(&y)` | Equal-length row or column vectors, returns a scalar |
| `x.try_sum()`, `x.try_mean()` | Row-major reduction. Empty sum is positive zero. Empty mean returns a shape error |
| `x.try_squared_error(&target)` | Sum of squared differences. Each residual and square must fit the tensor domain |
| `x.try_sgd(&gradient, rate)` | Same shape. Computes `x - rate * gradient` with rate in [0, 2^500] |

The checked tensor domain is finite with absolute magnitude at most 2^500. This applies to operands and tensor results. Scalar dot and sum results can exceed 2^500. Check before feeding them back into a tensor. NaN, infinity and any value outside the applicable bound return `ModelError::NumericalDomain`. Incompatible dimensions, buffer lengths and invalid empty operations return `ModelError::Shape`. The older `cpu`, `new`, `forward`, `step` and arithmetic methods without `try_` have different checks and can panic. In particular, `nn::Tensor::cpu` only checks shape.

## Train and resume

```rust
use nn::{Linear, ModelError, Tensor};

fn fit_line() -> Result<Linear, ModelError> {
    let x = Tensor::try_cpu(&[1.0, -1.0], 2, 1)?;
    let y = Tensor::try_cpu(&[3.0, -1.0], 2, 1)?;
    let w = Tensor::try_full(1, 1, 0.0)?;
    let b = Tensor::try_full(1, 1, 0.0)?;
    let model = Linear::try_new(w, b)?;
    model.try_fit(&x, &y, 0.125, 4)
}
```

The fitted `weight()` contains 1.875 and `bias()` contains 0.9375. Borrow them for inspection or call `into_parameters()` to take ownership. A checkpoint round trip followed by one more update gives 1.9375 and 0.96875.

For *m* samples, *k* input features and *n* outputs, construct weights of shape k×n and a 1×n bias. The input is m×k, the target m×n. Zero input features give a bias-only model. An empty batch is valid. Output width must be positive. `try_forward(&x)` evaluates `XW + b`, broadcasting the bias. A forward call accepts general tensor inputs and requires both the matrix product and the prediction to fit the tensor domain.

`try_fit(&x, &target, rate, steps)` performs full-batch gradient descent on **summed** squared error. For each update the scalar kernels evaluate

```text
residual = X W + b - target
weight_sum = transpose(X) residual
bias_sum = sum_rows(residual)
W' = W - rate * (weight_sum + weight_sum)
b' = b - rate * (bias_sum + bias_sum)
```

The sums follow row order. Every product and addition rounds separately. Reducing before doubling fixes the binary64 evaluation order. `try_step` requests one update. A zero-step run still validates its inputs and returns a copy. A rate of zero still evaluates the gradients. A large rate can increase the loss.

Weights, bias, training inputs, targets and every accepted parameter update are bounded by 2^200 in absolute value. The rate must be finite and in [0, 2^200]. Each prediction, residual, accumulated gradient and doubled gradient must fit 2^500. A rejected step returns an error for the entire call. The caller's model is unchanged, even if earlier steps succeeded. Keep the returned layer to continue training.

## Checkpoints

`model.to_bytes()` and `Linear::from_bytes(bytes)` operate in memory. `model.save_new(path)` refuses to replace an existing file. `Linear::load(path)` rejects trailing or malformed bytes. Use ordinary files in a directory you control. A failed write may leave a partial file. Only parameters and layer shape are saved. The caller supplies training data, rate and step count when resuming.

| Offset | Bytes | Meaning |
| --- | --- | --- |
| 0 | 8 | ASCII `BOROSLN1` |
| 8 | 1 | Unsigned input width k, 0 to 64 |
| 9 | 1 | Unsigned output width n, 1 to 64 |
| 10 | 8kn | Row-major weight values, little-endian binary64 |
| 10 + 8kn | 8n | Bias row in the same representation |

A file is exactly `10 + 8 * (k*n + n)` bytes, at most 33,290. Decode rejects non-finite parameters and magnitudes above 2^200. Signed zero and subnormals round-trip bit for bit. The API reports `LinearFileError::InvalidFormat` for malformed bytes and `LinearFileError::Io` for operating-system failures. The format has no integrity check. A changed in-domain parameter value can remain valid.

## Differentiation and optimizers

The experimental [autodiff example](../examples/autodiff/src/main.rt) fits a line using a fresh graph for each forward pass. `Tape::variable` and `constant` copy the values. `value` borrows an immutable snapshot. Use `add`, `sub`, `mul`, `matmul`, `linear`, `relu`, `transpose`, `broadcast_rows`, `sum`, `mean` and `squared_error` to build the graph. The ReLU derivative is zero at zero. Reductions on the tape produce a 1×1 tensor subject to the same magnitude check as every other tensor.

- `backward(&loss)` requires a tracked 1×1 loss. It accumulates all uses of each value and returns fresh gradients on each call.
- `backward_inputs(&loss)` discards intermediate gradients after propagation, keeping gradients for the input variables.
- `gradients.get(&v)` returns `Ok(None)` for a constant, disconnected variable or discarded gradient. `require(&v)` reports `NoGradient` in these cases. A constant loss also reports `NoGradient`.
- Foreign variables and variables created after a gradient snapshot report `WrongTape`. `clear()` releases the saved graph and invalidates its variables on that tape. Earlier snapshots can still read their original gradients. Use `node_count()` to monitor growth.
- A failed composite operation records no partial graph. A failed backward pass returns no partial gradients. Successful forward operations retain their tensors until you clear or drop the tape.

`Adam::try_new(parameter, rate, beta1, beta2, eps)` owns one parameter tensor. Its rate is in [0, 2^200], both betas are in [0, 1 − 2^-10], and epsilon is in [2^-40, 2^200]. `try_step(&grad)` requires a matching shape and absolute values up to 2^200 for parameters, gradients and moment buffers. Moments start at zero. The second moment must stay nonnegative. A successful update advances the bias-correction powers and counter. A failed update leaves that optimizer unchanged. Separate optimizers commit independently. There is no weight decay. Use `parameter()`, `first_moment()`, `second_moment()` and `step_count()` for inspection.

## Other experimental layers

- `Mlp::try_new(first, second)` takes two compatible Linear layers with positive hidden and output widths and applies ReLU between them. The update path requires parameters, inputs, targets and updated parameters bounded by 2^160 and a rate in [0, 2^160].
- `LayerNorm::try_new(gamma, beta, eps)` normalizes each row, with 1×n scale and shift, positive n and epsilon in [2^-40, 2^160]. Inputs, targets and parameters have magnitude at most 2^160. Its rate is in [0, 2^160].
- `Written` accepts forward and backward function pointers. The checked path limits buffers to 4,096 values and parameters must be nonempty. Callback values and updates must fit the general tensor domain. `try_step_list` stages updates before changing parameters. The caller is responsible for callback semantics, external effects and panics.
