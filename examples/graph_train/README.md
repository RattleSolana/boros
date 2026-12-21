# Can you catch a one-bit edit?

We flipped the sign of one weight in a [two-layer causal Transformer](../sequence/README.md). Both files generated **all 512 six-digit reversals correctly**. The models disagreed on 3,072 of 30,720 logits, yet chose the same digit on every step.

Starting at update 376, Boros replayed eight AdamW updates and located **`head.weight[0,0]`, bit 63**. The verifier takes the training request and a proposed result. It needs no copy or hash of the original final weights.

## Run the experiment

Use x86-64 Linux with AVX2 and Python 3.11+. From the repository root, [build the runtime](../../docs/runtime.md#build-once) with `sh scripts/build-runtime.sh "$RATTLE"` or point `BOROS_BIN_DIR` at the pinned executables. The synthetic sequence task needs no download.

```sh
run=$(mktemp -d)
python3 -B -m examples.graph_train.replay sequence "$run/test"
cmp examples/graph_train/sequence.json "$run/test/evidence.json"
```

The [training script](replay.py) replays 48 windows of eight steps each. All 384 updates reproduce the [original training loop's checkpoint](../sequence/evidence.json) byte for byte. It then makes two SafeTensors claims with the eight losses, weights and AdamW moments. Exactly one bit differs between the files.

Check either claim separately. Here the trusted digest identifies **the request**, including the state after step 376, batches, masks and optimizer rules. See the [recorded result](sequence.json).

```sh
request=fa5b7cf76fbe47b7b7cf130d068cb6b16ee245cdbbee91b407cb007563352a21
python3 -B -m examples.graph_train.one_bit "$run/test/last.gtr" \
  "$run/test/clean.safetensors" --expect "$request"
python3 -B -m examples.graph_train.one_bit "$run/test/last.gtr" \
  "$run/test/edited.safetensors" --expect "$request"
```

The first command prints `Exact replay` and returns 0. The edited claim returns 1. It reports byte 429,383 of the numerical response, parameter 28, element 0, byte 7, XOR 128. The same bit sits at byte 438,031 in the SafeTensors file. All offsets start at zero. The weight went from −0.23931426409005194 to +0.23931426409005194.

For an independent prediction check with CPU PyTorch and `safetensors`, run

```sh
python3 -B examples/sequence/check_torch.py --one-bit "$run/test"
```

The [PyTorch implementation](../sequence/check_torch.py) loads each file directly, generates all 3,072 digits autoregressively and compares the scores. The largest absolute logit change was about 1.63934.

## Try another model

```sh
python3 -B -m examples.graph_train.replay cnn "$run/cnn"
cmp examples/graph_train/cnn.json "$run/cnn/evidence.json"
```

This fetches [UCI Optdigits](../cnn/README.md) or accepts an existing ZIP with `--archive PATH`. All 720 updates in 96 windows reproduce the CNN checkpoint. Both experiments also change one bit of an AdamW second moment and test that replay identifies it.

Add `--keep` to retain every window as a `.bgraph` file. The Transformer requests total 790,801,632 bytes across the full run. Column operations reduced that from 1,224,912,096 bytes by replacing repeated element indices with row shapes. The loss history and final checkpoint bytes are unchanged. **Keep traces private.** They include training data, labels, model parameters and optimizer buffers. The sequence example always keeps its last request.

## What is checked

Run training and replay inside [a session](../graph_session/README.md) to reuse one process. Each call still supplies its parameters, slots, objective and schedule. Both worker modes use the same checked decoder and produce interchangeable traces.

The [Rattle training specification](../../rattle/graph_steps/specs/Lib.antt) connects the initial state, forward evaluations, scalar reverse passes, optional global clipping, per-parameter updates and encoded result. No external gradients enter the schedule. The [program specification](specs/Lib.antt) covers the successful I/O and the XOR of the replay with the claim. See [the Python API](../../docs/autograd.md#replay-custom-training) for a small example.

The [Python verifier](one_bit.py) checks the request digest, reads SafeTensors and translates the first differing byte to a parameter name and bit positions. The names, dataset construction, metric and choice of request are outside the Rattle proof. Replay establishes consistency with the supplied request. It cannot establish who executed the original run, the origin of its inputs or performance on other tasks. See the [trust boundary](../../docs/verification.md#trust-boundary).

<details>
<summary>Binary request and response formats</summary>

All numbers are little-endian. A request is limited to 512 MiB. Check the executable's exit status and expected output length before interpreting any output.

- `GTR1` and `GTR2` start with `<4sHHBBd>` containing the magic, parameter count (1–4,095), steps (1–65,535), optimizer slots (0–2), reserved zero and global norm limit (−1 disables clipping).
- Each initial parameter has `<HH>` dimensions followed by row-major binary64 values and then each optimizer slot in the same shape.
- In `GTR1` each step starts with a `<H>` count of extra [GRF1 frames](../graph/README.md). The current parameters are the implicit first nodes with flag 2. The extra nodes have flags zero. The last node is a scalar, and its reverse seed is 1. Each parameter then has the [OPT1 rule](../graph/README.md#opt1-optimizer-step) in a `<HH8d>` record.
- In `GTR2` the initial parameters are followed by all `steps × parameter_count` rules in step-major order, then a single `<H>` frame count and a single set of frames. The runtime reevaluates this graph from the latest parameters on every step. It rejects trailing bytes. The caller supplies the per-update bias correction divisors, just as in `GTR1`.
- The response holds every pre-update loss in order, followed by each final parameter and its slots, without dimension headers.
- The worker still accepts older explicit gather and scatter frames. When checking a supplied trace, the Python builder can reconstruct those offsets for compact windows and column operations. Changes to graph structure such as replacing a frozen comparison with a live one produce a new assignment. Old traces remain replayable under their original rules.
- `DGT1` contains `<4sI>` magic and claim length, the proposed response, then the complete `GTR1` or `GTR2` request. A successful comparison returns the full XOR mask. Only an all-zero mask indicates an exact numerical match.

</details>
