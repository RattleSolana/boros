# Training in Rattle

## Train, save and resume

The [proof-enabled example](../examples/workflow/src/main.rt) learns `y = 2x + 1` from two observations. It starts at zero, takes four full-batch SGD steps and writes a 26-byte checkpoint in memory. The fifth step uses the decoded parameters.

```rust
use boros::{Linear, Tensor};

// Inside the example's main function, each failure has a distinct exit code.
let Some(x) = Tensor::cpu(&[1.0, -1.0], 2, 1) else { return 1; };
let Some(y) = Tensor::cpu(&[3.0, -1.0], 2, 1) else { return 2; };
let Some(model) = Linear::zeros(1, 1) else { return 3; };
let Some(fitted) = model.fit(&x, &y, 0.125, 4) else { return 4; };

let bytes = fitted.to_bytes();
let Some(saved) = Linear::from_bytes(&bytes) else { return 9; };
let Some(next) = saved.fit(&x, &y, 0.125, 1) else { return 10; };
```

![The sum of squared errors falls from 10 to 0.0390625 at step four and 0.009765625 after reload. The final weight is 1.9375 and bias is 0.96875.](assets/workflow.png)

The proof checks these results for the example. The library contracts establish the binary64 update rule and bit-preserving checkpoint round trip for supported inputs. A training run can reject invalid shapes, nonfinite values or an out-of-range intermediate. The proof makes no claim that every dataset will converge.

### Keep the optimizer state

With momentum, two models can have identical weights and still take different next steps. The [checked momentum example](../examples/momentum_fit/README.md) saves the velocities, learning rate, momentum coefficient, update count and layer. Reloading the whole state gives a weight of **0.5** after the next update. Resetting the velocity gives **0.375**.

### Check another worker's result

Given a starting layer and the intended training inputs, [replay a claim](../examples/replay/README.md) before accepting a checkpoint.

```rust
let accepted = model.check_transition(&x, &y, 0.125, 4, &bytes);
```

Replay checks every output byte by repeating the updates. The [standalone verifier](../verify/README.md) accepts new batches and checkpoints on standard input without recompilation. Its proof covers the input bytes read and the conditions for returning success. Two different learning rates and step counts can produce identical weights. To learn which history a worker claims, you also need a record of the run.

[Exchange a signed run](../boros_run/README.md) to record the coordinator's assignment and each worker's answer. A recipient can verify the signatures, replay every update from zero and resume from an independently pinned checkpoint digest. The demo uses two local [proof-enabled workers](../examples/linear_fit/README.md) and a separately built verifier. The Python orchestration and signing sit outside the Rattle proof.

For a neural network, [submit a signed continuation](submissions.md) with `boros submit`. The recipient runs `boros verify-submission` with the original checkpoint, worker public key, training data and expected settings. The command prints the new checkpoint digest only after both the parent and the update pass replay.

### Share a batch across two threads

[Split the output columns](../examples/threads/README.md) to run two matrix products, forward passes or full training runs in parallel. Each thread keeps complete dot products. On success, the result is the ordered pair of serial answers, regardless of which finishes first. The two blocks can hold up to 128 outputs together.

### Go beyond a single layer

The [two-layer example](../examples/pullback/README.md) fits `y = 2|x|` with a ReLU hidden layer. Its proof checks the gradient formulas, updates both layers from the same forward pass and resumes from their encoded parameters. One SGD step reduces summed squared error on the three examples from **2 to 0.5185546875**.

```rust
use backward::{mlp_forward, mlp_step};

let Some((a, b)) = mlp_step(&first, &second, &x, &y, 0.0625) else { return 1; };
let Some(prediction) = mlp_forward(&a, &b, &x) else { return 2; };
```

For deeper models, [train a stack of up to 64 Linear layers](../examples/sequential_fit/README.md) with ReLU between layers. Supply a sequence of batches and learning rates. The standalone network verifier reads the initial layers, ordered updates and a claimed output, then checks the entire parameter stream.
