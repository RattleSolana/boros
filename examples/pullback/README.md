# Backpropagate through two layers

This example uses the typed [`boros`](../../rattle/boros/src/lib.rt) and [`backward`](../../rattle/backward/src/lib.rt) APIs. The model predicts with a Linear layer, a ReLU activation and a second Linear layer. One simultaneous SGD update reduces summed squared error from **2** to **0.5185546875** on three observations.

After the [compiler setup](../../README.md#run-the-proof), run these commands from the repository root.

```sh
bazel build --jobs=1 --lockfile_mode=error //examples/pullback
./bazel-bin/examples/pullback/pullback && echo 'Checked gradients and two-layer update passed'
```

## Fit a V shape

At inputs `-1`, `0` and `1`, the targets `2 |x|` are `[2, 0, 2]`. The initial hidden units compute `relu(x)` and `relu(-x)`. The output adds them, giving initial predictions `[1, 0, 1]`.

The [example](src/main.rt) trains the pair and predicts with the new layers. Its `#![total]` contract requires a proof that every `unwrap()` succeeds on these inputs. Handle `None` when training on data that can fall outside the supported domain.

```rust
let (a, b) = mlp_step(&first, &second, &x, &y, 0.0625).unwrap();
let pred = mlp_forward(&a, &b, &x).unwrap();
```

The incoming output gradient is `[-2, 0, -2]`. The two pullbacks use the original weights. The first layer changes its weight row to `[1.125, -1.125]` and its bias to `[0.125, 0.125]`. Both second-layer weights become `1.125` and its bias becomes `0.25`. The predictions are now `[1.65625, 0.53125, 1.65625]`. A rejected step returns `None` and leaves both input layers available.

The example also serializes both layers separately with `to_bytes()`, reloads them in the same order and checks two parameters after a second update. These two in-memory byte arrays contain layer parameters. The caller supplies the architecture, observations, order and learning rate when resuming.

## Use individual pullbacks

A pullback takes an incoming gradient and propagates it through one operation. For `Z = X W + b`, the input `X` has shape `m × k`, the weights `W` have shape `k × n`, and the incoming gradient `G` has shape `m × n`.

| API | Computation |
| --- | --- |
| `backward::squared_error(&prediction, &target)` | Double each residual before any matrix reduction. |
| `backward::matmul(&x, &w, &g)` | Return the two gradients `G Wᵀ` and `Xᵀ G`. |
| `backward::broadcast_rows(&g)` | Sum contributions from all rows in order, producing a single row. |
| `backward::linear(&layer, &x, &g)` | Return a `LinearGrad` with `input() = G Wᵀ`, `weight() = Xᵀ G` and `bias() = ones(1, m) G`. |
| `backward::relu(&z, &g)` | Keep the incoming value where `z > 0`. Return positive zero otherwise, including at both signed zeros. |
| `g.add(&other)` | Add matching input, weight and bias contributions in caller order. Use when both the layer and input are shared. |
| `g.apply(&layer, rate)` | Return a new Linear layer with a simultaneous SGD update to weight and bias. |

These functions accept the [CPU shapes and numerical domain](../../docs/api.md) of `Tensor` and `Linear`. A mismatched shape, an out-of-domain intermediate, an invalid learning rate or an inadmissible updated layer causes rejection. The caller must supply the corresponding forward operands and route gradients correctly. Shape checks alone cannot identify which forward pass a tensor came from. To share only an input across two layers, add the two input gradients with `Tensor::add` and keep their parameter updates separate.

## Verification scope

The [contracts](../../rattle/backward/src/lib.rt) and [AnTT specifications](../../rattle/backward/specs/Lib.antt) define the ordered binary64 pullback formulas, their acceptance conditions and the simultaneous two-layer update. The example checks a matrix gradient, shared contributions, activation behavior, invalid calls and the final training result. These contracts describe a prescribed floating-point implementation of the usual reverse-mode rules. Differentiability of rounded arithmetic, convergence and the experimental dynamic tape are outside their scope.

The single-layer `Linear::fit` path doubles its gradients *after* reduction. The pullback API doubles each residual *before* reduction, so their rounding and rejection behavior may differ.

For separate numerical tests of both unproved compiler modes, run

```sh
python3 -B check/backward.py "$RATTLE"
```

The tests compare actual executable output bits with a scalar Python calculation and check gradients by central differences away from ReLU kinks. They also exercise two-step checkpoint continuation, empty batches, bias-only inputs, cancellation and rejection paths. With CPU PyTorch installed they compare both layers and the input gradients with autograd. Pass `--require-torch` to require that comparison.
