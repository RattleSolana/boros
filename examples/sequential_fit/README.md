# Train a dense network and verify its checkpoint

`//sequential` trains **1 to 64 Linear layers** with a ReLU after each hidden layer. You supply the initial parameters and the ordered mini-batches. The [standalone verifier](verify_net/src/main.rt) reads those inputs and a candidate checkpoint, replays every update and checks the entire result byte for byte.

On the [handwritten digit example](../classify/README.md), the verifier accepted the model after **7,200 updates**. Changing one bit in the last bias caused rejection. The model has 4,810 binary64 parameters in a 64 → 64 → 10 network.

## Start with three layers

From the repository root, follow the [compiler setup](../../README.md#run-the-proof) on x86-64 Linux. Then build the example and verifier.

```sh
bazel build --jobs=1 --lockfile_mode=error //examples/sequential_fit //examples/sequential_fit/verify_net
./bazel-bin/examples/sequential_fit/sequential_fit && echo 'Three-layer update and replay passed'
verifier=./bazel-bin/examples/sequential_fit/verify_net/verify_net
cmp "$verifier" "$verifier.verdict"
printf '%s  %s\n' "$(cat examples/sequential_fit/verify_net/verdict.sha256)" "$verifier" | sha256sum -c -
test ! -e "$verifier.verdict.axioms"
```

The [example](src/main.rt) starts with scalar weights `[1, 2, 3]` and zero biases. For inputs `[-1, 1]` and targets `[1, 7]`, one SGD update with rate 1/256 reduces summed squared error from 2 to about 0.8923. The example's [contract](specs/Lib.antt) fixes all six updated parameters. A second case applies two different batches, checks the final claim and rejects the starting model as a claim.

| Quantity | Before | After |
| --- | --- | --- |
| Weights | 1, 2, 3 | 1.046875, 2.0234375, 3.015625 |
| Biases | 0, 0, 0 | 0.046875, 0.0234375, 0.015625 |
| Predictions | 0, 6 | 0.0863037109375, 6.760288238525391 |

## Train with your own batches

Add [`//sequential`](../../sequential/BUILD.bazel) and [`//boros`](../../boros/BUILD.bazel) to the dependencies of your Rattle target. Use a slice of `Linear` layers in forward order. This function takes ownership of one batch and borrows the original layers.

```rust
use boros::{Linear, Tensor};
use sequential::{Batch, fit, forward};

fn train_and_predict(layers: &[Linear], x: Tensor, y: Tensor, query: &Tensor) -> Option<Tensor> {
    let batches = [Batch::new(x, y, 0.00390625)];
    let Some(updated) = fit(layers, &batches) else { return None; };
    forward(&updated, query)
}
```

| [API](../../sequential/src/lib.rt) | Behavior |
| --- | --- |
| `forward(&layers, &x)` | Predict one row per observation. The final layer is linear. |
| `step(&layers, &x, &y, rate)` | Return new layers for one simultaneous SGD update. Every pullback uses the old parameters. |
| `Batch::new(x, y, rate)` | Own the input tensor, target tensor and learning rate for one update. Validation happens in `fit`. |
| `fit(&layers, &batches)` | Apply a nonempty slice of batches in order. Resume by passing the returned layers to another call. |
| `to_bytes(&layers)` | Concatenate complete [BOROSLN1](../../docs/api.md#checkpoints) records in forward order. |
| `check_transition(&layers, &batches, &claim)` | Accept exactly the byte payload obtained by a successful `fit`. |

Each batch has up to 64 rows. Input width ranges from 0 to 64. Each layer has 1 to 64 outputs. Adjacent dimensions must match. Parameters must have magnitude at most 2^200. Tensor elements and tensor results must stay within 2^500 in magnitude. Rates must lie in [0, 2^500]. An invalid layer chain, batch or intermediate makes the entire fit return `None`. The original parameters remain available.

The loss is **summed squared error**. To average over a nonempty batch, divide the base rate by the number of rows. The [pullbacks](../pullback/README.md) double each residual before reduction and set the ReLU derivative to zero at zero. Multiplications and additions use a fixed binary64 order. The single-layer `Linear::fit` recurrence doubles gradients after reduction. Use the same recurrence on both sides of a replay.

## Verify the handwriting model

Use the [digit demo](../classify/README.md) to generate a candidate. The [Python helper](digits.py) checks the official training CSV digest and reconstructs the initial model, 120 epoch-specific shuffles and all per-batch rates. It checks the candidate's outer `BOROSDG1` header and passes its 38,500-byte parameter payload to the verifier.

```sh
run=$(mktemp -d)
python3 -B examples/classify/demo.py "$RATTLE" "$run/digits"
python3 -B examples/sequential_fit/digits.py "$run/digits/train.csv" "$run/digits/digits.bin" \
  > "$run/request.seq"
"$verifier" < "$run/request.seq" && echo 'Accepted all 7,200 updates'
```

The request occupies 271,749,328 bytes. The verifier buffers the request and materializes the batches in memory. Replaying costs another training run. You can also pipe the helper directly into the verifier. Use a deadline for an untrusted input stream because the verifier waits for EOF.

The [AnTT specification](verify_net/specs/Lib.antt) and [I/O proof](verify_net/proofs/Lib.antt) bind exit 0 to the actual stdin bytes through a successful EOF read. The [network specification](../../sequential/specs/Lib.antt) defines the ordered training recurrence for those bytes. Acceptance establishes the final parameter values under that recurrence. It cannot identify the producer or show which implementation the producer ran. The intended dataset, starting model, order and rates must come from a trusted source. The Python recipe, training program, dataset provenance, generalization accuracy and convergence are outside the proof.

## SEQ1 request format

All numbers are little-endian. Matrix data uses row-major binary64. Each request contains these fields in order.

| Field | Encoding |
| --- | --- |
| Header | ASCII `SEQ1`, one byte for depth, one zero byte, a two-byte unsigned batch count |
| Initial model | One complete BOROSLN1 record per layer, in forward order |
| Each batch | Four bytes `m, k, n, 0`, binary64 rate, `m × k` features, then `m × n` targets |
| Claimed result | One complete BOROSLN1 record per updated layer in the same order, followed by EOF |

The executable allows 1 to 8,192 batches and at most 288 MiB per request. Here `m` is that batch's row count, `k` the input width and `n` the output width. A malformed or inconsistent request exits 1. A failed input read exits 2. Accept only normal exit 0.

## Test the implementation

```sh
python3 -B check/sequential.py "$RATTLE" --replay "$verifier" --digits "$run/digits"
```

Omit `--digits` to run offline. The [test suite](../../check/sequential.py) compares the unproved baseline and optimized builds against ordered scalar calculations. It also exercises the proof-enabled executable with maximum dimensions, changed batch order, truncated frames, signed zero and invalid parameters. The optional digit check verifies the full expected request digest, runs the verifier and repeats with a one-bit change in the last bias.
