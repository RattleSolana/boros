# Train one Linear assignment

`linear_fit` accepts a starting [BOROSLN1 checkpoint](../../docs/api.md#checkpoints), an ordered batch, a learning rate and a step count. The worker writes the complete updated checkpoint to stdout. A coordinator can independently [replay the result](../../verify/README.md) against its original inputs.

The [worker](src/main.rt) calls `boros::Linear::fit` directly. The [AnTT contract](specs/Lib.antt) relates the bytes read from stdin through EOF to the exact serialized result of that recurrence. The [I/O proof](proofs/Lib.antt) requires the complete result on stdout for a successful exit, including across short writes.

## Train and replay

After the [compiler setup](../../README.md#run-the-proof) on x86-64 Linux, build both executables from the repository root and check their pins.

```sh
bazel build --jobs=1 --lockfile_mode=error //examples/linear_fit //verify
worker=./bazel-bin/examples/linear_fit/linear_fit
verifier=./bazel-bin/verify/verify
for target in examples/linear_fit verify; do
  binary="./bazel-bin/$target/${target##*/}"
  cmp "$binary" "$binary.verdict"
  test ! -e "$binary.verdict.axioms"
  printf '%s  %s\n' "$(cat "$target/verdict.sha256")" "$binary" | sha256sum -c -
done
```

Fit a line through two observations. Four steps from zero give a weight of 1.875 and a bias of 0.9375.

```sh
python3 -B - "$worker" "$verifier" <<'PY'
import struct
import subprocess
import sys
from verify.packet import Batch, HEADER, zeros

batch = Batch.from_csv("examples/csv/train.csv", 1)
start = zeros(batch.inputs, batch.outputs)
steps, rate = 4, 0.125
header = HEADER.pack(b"LIN1", batch.rows, batch.inputs, batch.outputs, steps, rate)
request = header + start + batch.features + batch.targets
model = subprocess.check_output([sys.argv[1]], input=request, timeout=30)
claim = batch.packet(start, model, steps, rate)
subprocess.run([sys.argv[2]], input=claim, timeout=30, check=True)
print(struct.unpack_from("<dd", model, 10))
PY
```

To resume, use the returned model as the next starting checkpoint. To split a job by output columns, give every worker the same feature rows in the same order. Slice the target, weight and bias columns together. Replay each worker's reply against its assigned columns before interleaving the resulting weight rows and bias row in column order.

## Wire format

A LIN1 packet has the [SGD1](../../verify/README.md#request-format) layout with a different magic and no final claim. All numbers are little-endian. Each matrix is a row-major array of binary64 values.

| Field | Layout |
| --- | --- |
| Header | ASCII `LIN1` followed by unsigned bytes for rows `m`, input width `k`, output width `n` and steps |
| Rate | One binary64 number |
| Starting model | One complete BOROSLN1 record of `10 + 8 × (k + 1) × n` bytes |
| Features | `m × k` values |
| Targets | `m × n` values followed by EOF |

The request limit is 98,842 bytes. The worker allows 0–64 rows, 0–64 inputs, 1–64 outputs and 0–255 full-batch steps. The [Linear training limits](../../docs/api.md#train-and-resume) apply to the initial data, every update and the final model. For SGD1 replay, change the first four bytes to `SGD1` and append the complete worker output.

Only accept a normal exit 0. Invalid requests exit 1. An I/O failure can exit 2 or interrupt the process. Discard partial output and set a deadline when reading from a pipe. The worker waits for EOF.

The proof covers the requested binary64 computation and I/O. The caller chooses the trusted training data and starting model. Replaying equal output bytes alone cannot identify a producer, prove a particular device ran the job or distinguish schedules that lead to the same parameters.

## Check the worker

```sh
python3 -B check/linear_fit.py "$worker" "$verifier"
```

The [tests](../../check/linear_fit.py) compare every output byte with an independent scalar reference and replay each result. They exercise three output shards, resumed training, signed zero, a subnormal, the maximum request, malformed data, EOF and I/O failures.
