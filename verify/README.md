# Verify a worker's Linear checkpoint

The `verify` executable reads one binary request on standard input. It reloads a starting layer, repeats full-batch training and compares every byte of the resulting checkpoint with the supplied claim. **Exit 0 requires a successful end-of-input read and a valid transition for the bytes actually received.** The [AnTT specification](specs/Lib.antt) and [I/O proof](proofs/Lib.antt) describe this contract.

[The executable digest](verdict.sha256) records the exact x86-64 verifier used here. The full release check rebuilds it and requires the same digest for the program and its verdict. After the build you can check the bytes directly.

```sh
printf '%s  %s\n' "$(cat verify/verdict.sha256)" bazel-bin/verify/verify | sha256sum -c -
cmp bazel-bin/verify/verify bazel-bin/verify/verify.verdict
test ! -e bazel-bin/verify/verify.verdict.axioms
```

The worker may use another implementation. The verifier only needs the intended inputs and a claimed result. Replaying costs a full local training run.

## Try it

Use [the pinned toolchain](../README.md#run-the-proof). Build the proof-enabled verifier once. The experimental CSV program serves as a worker for this example.

```sh
bazel build --jobs=1 --lockfile_mode=error //verify
run=$(mktemp -d)
sh examples/csv/build.sh "$RATTLE" "$run/boros"
"$run/boros" fit examples/csv/train.csv 1 4 0.125 "$run/model.bin"

python3 -B verify/packet.py examples/csv/train.csv "$run/model.bin" \
  --outputs 1 --steps 4 --rate 0.125 > "$run/request"
./bazel-bin/verify/verify < "$run/request" && echo 'Accepted four-step training'
```

To verify continuation, give the verifier the trusted previous checkpoint.

```sh
"$run/boros" resume "$run/model.bin" examples/csv/train.csv 1 0.125 "$run/next.bin"
python3 -B verify/packet.py examples/csv/train.csv "$run/next.bin" \
  --initial "$run/model.bin" --outputs 1 --steps 1 --rate 0.125 > "$run/next-request"
./bazel-bin/verify/verify < "$run/next-request" && echo 'Accepted continuation'
```

Try verifying `model.bin` from zero with one step at the original rate. The verifier exits 1. Run `python3 -B check/verify.py ./bazel-bin/verify/verify` for independent positive and negative cases spanning empty dimensions, odd widths, signed zero, short reads and the maximum request.

## Request format

An `SGD1` request has a 16-byte header followed by four fields. All numbers are little-endian. Matrices use row-major binary64. Let `m`, `k`, `n` be the row count, input width and output width. Each checkpoint is `L = 10 + 8 * (k + 1) * n` bytes.

| Offset | Bytes | Meaning |
| --- | ---: | --- |
| 0 | 4 | ASCII `SGD1` |
| 4 | 4 | Unsigned bytes `m`, `k`, `n`, number of SGD updates |
| 8 | 8 | Learning rate as binary64 |
| 16 | L | Trusted initial [BOROSLN1](../docs/api.md#checkpoints) layer |
| 16 + L | 8mk | Feature matrix |
| 16 + L + 8mk | 8mn | Target matrix |
| 16 + L + 8mk + 8mn | L | Claimed final BOROSLN1 layer |

The verifier accepts dimensions up to 64, at least one output, and 0–255 steps. A request is at most 132,132 bytes. The [Python helper](packet.py) supports nonempty CSV batches with at least one input and defaults to an all-zero model. The numeric limits and exact SGD evaluation order are documented in the [CPU API](../docs/api.md#train-and-resume).

| Exit | Meaning |
| ---: | --- |
| 0 | Accepted |
| 1 | Rejected input or inconsistent checkpoint |
| 2 | Standard input read error |

Require normal exit 0. Treat a timeout, missing verdict, signal or other failure as a failed check. Set a deadline when the input stream comes from outside your process. A sender can leave a pipe open.

## What acceptance means

Assemble the request from your chosen initial state, data order, rate and step budget. Trusting all these fields to the worker lets them choose a different problem. Review the [Rattle assumptions](../docs/verification.md#trust-boundary) and build the verifier locally. The Python packer, CSV conversion, worker, operating system and storage remain separate trust boundaries.

The proof covers the bytes read by the verifier. It establishes consistency of an output with a specified computation. It cannot identify who produced those bytes, guarantee model quality or determine the unique history of an output. The [two-schedule example](../examples/replay/README.md) illustrates why.
