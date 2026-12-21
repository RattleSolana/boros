# Check a training transition

A worker returns a Linear checkpoint. Given the starting model, ordered batch, learning rate and step count, can we accept its result?

```rust
let accepted = start.check_transition(&x, &y, rate, steps, &claimed_bytes);
```

The verifier repeats the updates locally. The [contract](../../rattle/boros/src/lib.rt) requires both directions. Acceptance implies that every input and update is admissible and every byte matches the specified result. An admissible run with that exact result must pass. Invalid training and any other byte string return `false`. This includes changes to a signed zero.

## Run the example

From the repository root after [linking Rattle](../../README.md#run-the-proof), run

```sh
bazel build --jobs=1 --lockfile_mode=error //examples/replay
./bazel-bin/examples/replay/replay && echo "Checkpoint replay passed"
```

The [example](src/main.rt) fits the same two points as the [workflow](../workflow). All runs start at zero.

| Learning rate | Steps | Weight | Bias | Matches the four-step checkpoint |
| ---: | ---: | ---: | ---: | --- |
| 0.125 | 4 | 1.875 | 0.9375 | Yes |
| 0.234375 | 1 | 1.875 | 0.9375 | Yes |
| 0.125 | 1 | 1.0 | 0.5 | No |

The first two schedules yield **the same 26 bytes**. A checkpoint alone cannot establish a training history. Replay checks consistency with a particular claim. The example also rejects an invalid rate and a truncated checkpoint, then checks the fifth step against uninterrupted training.

## Limits

Choose the initial state, batch, rate and step budget independently of the worker. Verification costs a full local recomputation plus serialization. A successful replay gives no evidence of who ran the original computation, when they ran it, or whether they used a particular machine. See [the proof boundary](../../docs/verification.md).
