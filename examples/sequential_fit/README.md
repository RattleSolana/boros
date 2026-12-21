# Train a dense network and verify its checkpoint

`//rattle/sequential` trains **1 to 64 Linear layers** with a ReLU after each hidden layer. You supply the initial parameters and the ordered mini-batches. The [trainer](train_net/src/main.rt) writes a new stack of layers. The [standalone verifier](verify_net/src/main.rt) reads those inputs and a candidate checkpoint, replays every update and checks the entire result byte for byte.

On the [handwritten digit example](../classify/README.md), the trainer reproduced **all 38,500 parameter bytes** of the model after **7,200 updates**. [Changing one bit in the last bias](../../docs/one-bit.md) caused rejection even though every predicted label stayed the same. The model has 4,810 binary64 parameters in a 64 → 64 → 10 network.

## Check every starter update

A final checkpoint answers one question. Does training on the supplied batches reproduce these weights? A saved history lets us also ask whether **each individual update** agrees with its preceding state.

We trained the [circle demo](../../docs/starter.md) on Apple Silicon and reproduced the model on x86-64 Linux. The [portable recorder](trail.py) repeats the same deterministic training while saving one 516-byte state per batch. The final state must match the supplied demo model. Run these commands from the Boros checkout on the recording machine.

```sh
python3 -B -m boros project demo --engine portable --out my-network
python3 -B examples/sequential_fit/trail.py record my-network/model.bnet circle.trail
```

Send just `circle.trail` to an x86-64 Linux verifier with the same source and [pinned runtime](../../docs/runtime.md#build-once). This example fixes the synthetic dataset, initialization, shuffle and update schedule in code. The verifier takes no reference checkpoint or hash of the final weights.

```sh
python3 -B examples/sequential_fit/trail.py check circle.trail --challenge
```

Each successful [Rattle comparison](diff_net/README.md) returns a 516-byte XOR mask. Only an all-zero mask admits the next starting state. The first mismatch stops verification. The recorder writes 500 states in order without a file header. The [recorded result](trail.json) covers all **258,000 bytes**.

With `--challenge`, the program first checks the complete run. Then it flips bit 0 in a copy of the first weight from update 237 and checks the altered history independently. The final state stays identical. Replay reports **update 237, byte 121,786**, where `01100101` became `01100100`. Update numbers start at one and byte offsets start at zero. To test a supplied history directly, omit `--challenge`. A mismatch returns status 1.

The edit is in the saved history. We did not resume training from the edited weight. Each Rattle invocation checks one numerical transition. Python prepares batches, sequences the invocations and labels the changes. This checks consistency with the chosen task. It cannot prove who originally trained the model. Keep real training states private.

## Start with three layers

From the repository root, follow the [compiler setup](../../README.md#run-the-proof) on x86-64 Linux. Then build the example, trainer and verifier.

```sh
bazel build --jobs=1 --lockfile_mode=error //examples/sequential_fit \
  //examples/sequential_fit/train_net //examples/sequential_fit/verify_net
./bazel-bin/examples/sequential_fit/sequential_fit && echo 'Three-layer update and replay passed'
trainer=./bazel-bin/examples/sequential_fit/train_net/train_net
cmp "$trainer" "$trainer.verdict"
printf '%s  %s\n' "$(cat examples/sequential_fit/train_net/verdict.sha256)" "$trainer" | sha256sum -c -
test ! -e "$trainer.verdict.axioms"
verifier=./bazel-bin/examples/sequential_fit/verify_net/verify_net
cmp "$verifier" "$verifier.verdict"
printf '%s  %s\n' "$(cat examples/sequential_fit/verify_net/verdict.sha256)" "$verifier" | sha256sum -c -
test ! -e "$verifier.verdict.axioms"
```

The [example](src/main.rt) starts with scalar weights `[1, 2, 3]` and zero biases. For inputs `[-1, 1]` and targets `[1, 7]`, one SGD update with rate 1/256 reduces summed squared error from 2 to about 0.8923. The example's [contract](specs/Lib.antt) fixes all six updated parameters. It also saves and reloads the stack, then checks a second update that reduces the error to about 0.6770. A separate case applies two different batches, checks the final claim and rejects the starting model as a claim.

| Quantity | Before | After |
| --- | --- | --- |
| Weights | 1, 2, 3 | 1.046875, 2.0234375, 3.015625 |
| Biases | 0, 0, 0 | 0.046875, 0.0234375, 0.015625 |
| Predictions | 0, 6 | 0.0863037109375, 6.760288238525391 |

## Train with your own batches

Add [`//rattle/sequential`](../../rattle/sequential/BUILD.bazel) and [`//rattle/boros`](../../rattle/boros/BUILD.bazel) to the dependencies of your Rattle target. Use a slice of `Linear` layers in forward order. This function takes ownership of one batch and borrows the original layers.

```rust
use boros::{Linear, Tensor};
use sequential::{Batch, fit, forward};

fn train_and_predict(layers: &[Linear], x: Tensor, y: Tensor, query: &Tensor) -> Option<Tensor> {
    let batches = [Batch::new(x, y, 0.00390625)];
    let Some(updated) = fit(layers, &batches) else { return None; };
    forward(&updated, query)
}
```

| [API](../../rattle/sequential/src/lib.rt) | Behavior |
| --- | --- |
| `forward(&layers, &x)` | Predict one row per observation. The final layer is linear. |
| `step(&layers, &x, &y, rate)` | Return new layers for one simultaneous SGD update. Every pullback uses the old parameters. |
| `Batch::new(x, y, rate)` | Own the input tensor, target tensor and learning rate for one update. Validation happens in `fit`. |
| `fit(&layers, &batches)` | Apply a nonempty slice of batches in order. Resume by passing the returned layers to another call. |
| `to_bytes(&layers)` | Concatenate complete [BOROSLN1](../../docs/api.md#checkpoints) records in forward order. |
| `from_bytes(&payload, depth)` | Decode exactly 1 to 64 complete records. A wrong depth, malformed record or trailing byte causes rejection. |
| `check_transition(&layers, &batches, &claim)` | Accept exactly the byte payload obtained by a successful `fit`. |

Each batch has up to 64 rows. Input width ranges from 0 to 64. Each layer has 1 to 64 outputs. Adjacent dimensions must match. Parameters must have magnitude at most 2^200. Tensor elements and tensor results must stay within 2^500 in magnitude. Rates must lie in [0, 2^500]. An invalid layer chain, batch or intermediate makes the entire fit return `None`. The original parameters remain available.

The loss is **summed squared error**. To average over a nonempty batch, divide the base rate by the number of rows. The [pullbacks](../pullback/README.md) double each residual before reduction and set the ReLU derivative to zero at zero. Multiplications and additions use a fixed binary64 order. The single-layer `Linear::fit` recurrence doubles gradients after reduction. Use the same recurrence on both sides of a replay.

## Save, reload and resume

The layer payload stores all weights and biases. Each record gives its own shape. Supply the expected depth separately, along with the next ordered batches. The decoder validates each record. Forward and training calls check that adjacent shapes connect.

```rust
let payload = sequential::to_bytes(&trained);
let Some(restored) = sequential::from_bytes(&payload, trained.len()) else { return None; };
sequential::fit(&restored, &next_batches)
```

The [round-trip proof](../../rattle/sequential/proofs/Lib.antt) preserves layer order, every binary64 parameter and the one-row bias shape. The [example](src/main.rt) proves the save and load calls succeed for every supported stack depth. File storage, authentication and the choice of subsequent batches belong to the caller.

## Reproduce the handwriting model

The [digit demo](../classify/README.md) uses a dynamic autodiff tape to train its classifier. Run it once to get the data and the reference model. The [Python helper](digits.py) checks the official training CSV digest and reconstructs the initialization, 120 epoch-specific shuffles and all per-batch rates.

```sh
run=$(mktemp -d)
python3 -B examples/classify/demo.py "$RATTLE" "$run/digits"
python3 -B examples/sequential_fit/digits.py --train "$run/digits/train.csv" \
  | "$trainer" > "$run/layers.bin" && echo 'Trained with FIT1'
tail -c +13 "$run/digits/digits.bin" | cmp - "$run/layers.bin"
```

The trainer reads only the initial model and training schedule. Its stdout contains both full BOROSLN1 records in layer order. The reference model also has a 12-byte `BOROSDG1` envelope, so the comparison skips this header. For a separate replay, supply the candidate to the helper. This checks its envelope and appends the claimed payload to a SEQ1 request.

```sh
python3 -B examples/sequential_fit/digits.py "$run/digits/train.csv" "$run/digits/digits.bin" \
  | "$verifier" && echo 'Accepted all 7,200 updates'
```

The training request occupies 271,710,828 bytes. The replay request adds 38,500 bytes. Both executables buffer the full input and materialize the batches in memory. Replaying costs another training run. Use a deadline for an untrusted stream because both executables wait for EOF.

## What exit 0 establishes

The shared [packet decoder](net_packet/src/lib.rt) and [AnTT specification](net_packet/specs/Lib.antt) bind the complete stdin request to the [ordered training recurrence](../../rattle/sequential/specs/Lib.antt).

* The [training proof](train_net/proofs/Lib.antt) requires a successful EOF read before any output and establishes the exact trained parameter bytes on stdout, including across short writes.
* The [verification proof](verify_net/proofs/Lib.antt) requires EOF and equality of every claimed byte with the replayed result. Acceptance cannot identify the producer or show which implementation the producer ran.

Supply the intended dataset, starting model, order and rates from a trusted source. The Python recipe, original dynamic tape, dataset provenance, generalization accuracy and convergence are outside these proofs.

## FIT1 and SEQ1 request formats

All numbers are little-endian. Matrix data uses row-major binary64. Each request contains these fields in order.

| Field | Encoding |
| --- | --- |
| Header | ASCII `FIT1` for training or `SEQ1` for replay, one byte for depth, one zero byte, a two-byte unsigned batch count |
| Initial model | One complete BOROSLN1 record per layer, in forward order |
| Each batch | Four bytes `m, k, n, 0`, binary64 rate, `m × k` features, then `m × n` targets |
| FIT1 end | EOF immediately after the last target |
| SEQ1 end | One complete BOROSLN1 record per updated layer in the same order, followed by EOF |

Both executables allow 1 to 8,192 batches and at most 288 MiB per request. Here `m` is that batch's row count, `k` the input width and `n` the output width. A malformed or inconsistent request exits 1. An I/O failure can exit 2. Accept output only on normal exit 0. A failed write can leave a partial file.

## Test the implementation

```sh
python3 -B check/sequential.py "$RATTLE" --train "$trainer" --replay "$verifier" --digits "$run/digits"
```

Omit `--digits` to run offline. The [test suite](../../check/sequential.py) compares the unproved baseline and optimized builds against ordered scalar calculations before and after a save and reload. It checks a 64-layer stack of 64 × 64 weights, short and malformed payloads, signed zero and a subnormal. It also exercises both proof-enabled executables with maximum dimensions, changed batch order, truncated frames, signed zero and invalid parameters. The optional digit check verifies the request digests, compares the trained bytes, runs the verifier and repeats with a one-bit change in the last bias.
