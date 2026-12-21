# Resume momentum SGD without losing the update history

A trained layer alone cannot tell the next step how fast its weights were moving. In this [checked example](src/main.rt), restoring the optimizer gives a second weight of **0.5**. Restoring only the layer gives **0.375**. The inputs, weights, target, rate and momentum coefficient at the start of that step are identical.

| State after the update | Count | Weight velocity | Weight | Bias |
| --- | ---: | ---: | ---: | ---: |
| First update | 1 | −2 | 0.25 | 0.25 |
| Resume the full state, then update | 2 | −2 | 0.5 | 0.5 |
| Start a fresh optimizer on the saved layer, then update | 1 | −1 | 0.375 | 0.375 |

## Run the proof

With the [pinned compiler](../../README.md#run-the-proof) on x86-64 Linux with AVX2, run these commands from the Boros root.

```sh
export RATTLE="${RATTLE:-../rattle}"
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/momentum_fit
./bazel-bin/examples/momentum_fit/momentum_fit && echo 'Optimizer resume passed'
```

The example checks that the saved state can be decoded and that a resumed update produces exactly the checkpoint obtained by replaying both steps from the initial state. It also covers zero momentum, rejected inputs and a two-layer network whose hidden unit reaches zero while its bias velocity is still nonzero.

## Use the optimizer

```rust
use boros::{Linear, Tensor};
use momentum::Momentum;

let Some(x) = Tensor::full(1, 1, 1.0) else { return 1; };
let Some(layer) = Linear::zeros(1, 1) else { return 2; };
let Some(start) = Momentum::new(layer, 0.125, 0.5) else { return 3; };
let Some(first) = start.step(&x, &x) else { return 4; };
let saved = first.to_bytes();

let Some(restored) = Momentum::from_bytes(&saved) else { return 5; };
let Some(next) = restored.step(&x, &x) else { return 6; };
if !start.check_fit(&x, &x, 2, &next.to_bytes()) { return 7; }
```

The [optimizer](../../rattle/momentum/src/lib.rt) owns its layer. Call `state.layer().forward(&x)` for predictions. The getters `state.velocity().weight()`, `state.velocity().bias()`, `state.steps()`, `state.rate()` and `state.beta()` expose its history and configuration.

| Operation | Behavior |
| --- | --- |
| `Momentum::new(layer, rate, beta)` | Start at count zero with exact positive zeros for velocity |
| `state.step(x, y)` | One full-batch update for summed squared error |
| `state.fit(x, y, steps)` | Repeat on the same batch. A zero-step call checks the shapes and returns an exact copy |
| `state.apply(grad)` | Apply a [typed Linear pullback](../../rattle/backward/src/lib.rt) supplied by the caller |
| `momentum::mlp_step(first, second, x, y)` | Update Linear → ReLU → Linear from the original layers. Counts must agree. Save both returned states together in layer order |
| `state.check_transition(x, y, claimed)` | Replay one full-batch update and compare every byte |
| `state.check_fit(x, y, steps, claimed)` | Replay the complete fit, including every intermediate validation |

For each weight and bias the [specification](../../rattle/momentum/specs/Lib.antt) fixes the binary64 recurrence

```text
velocity' = beta * velocity + gradient
parameter' = parameter - rate * velocity'
```

The gradient doubles each residual before the ordered matrix products. Each multiply and add rounds separately. Setting `beta` to zero removes the carried momentum term. A zero learning rate still updates the history and step count.

The rate must be in [0, 2²⁰⁰] and beta in [0, 1). Layer parameters and velocity entries are bounded in magnitude by 2²⁰⁰. All [tensor and pullback checks](../../docs/verification.md) still apply. Shape mismatch, invalid values, an out-of-range intermediate or a counter that cannot increment returns `None`. No failed run publishes a partial update. The original borrowed state remains usable.

## Checkpoint layout

`BOROSMO1` is a little-endian binary record. For *k* inputs and *n* outputs each of the two complete `BOROSLN1` records has *L* = 10 + 8 × (*k* + 1) × *n* bytes.

| Byte range | Content |
| --- | --- |
| 0–7 | ASCII `BOROSMO1` |
| 8–15 | Completed updates as unsigned 64-bit integer |
| 16–23 | Learning rate as binary64 |
| 24–31 | Momentum coefficient as binary64 |
| 32 through 31 + *L* | Current layer weights and bias |
| 32 + *L* through 31 + 2 × *L* | Current velocity for weights and bias |

The decoder requires matching dimensions and exact record lengths. It rejects a layer-only checkpoint. Use `Linear::from_bytes` followed by `Momentum::new` to deliberately start fresh. Signed zeros survive serialization. The maximum counter value is readable and cannot be advanced.

The [proof](../../rattle/momentum/proofs/Lib.antt) establishes a round trip for valid states and the exact accepted transitions. A structurally valid file can still contain invented history. To check a claimed run, start with a trusted state and trusted data, then replay the intended steps. This API does not authenticate a sender, bind separate layer files to one run or verify storage and transport.

## Check actual saved files

```sh
python3 -B check/momentum.py "$RATTLE"
# Optional comparison in an environment with CPU PyTorch
python3 -B check/momentum.py "$RATTLE" --torch
```

The [executable test](../../check/momentum.py) builds separate unproved baseline and O3 drivers. Each writes a real file for the other to read, resume for two steps and compare byte for byte with an independent result. The test checks 40 states per build across linear and two-layer training, malformed records, signed zero, a full 64 × 64 layer and an exhausted counter. It also changes a single velocity bit in a valid file and confirms replay fails. The optional PyTorch check compares parameters and active momentum buffers over seven schedules with relative tolerance 1e-10 and absolute tolerance 1e-12. The ordered Python reference must match every byte.
