# Check a worker's submission

A colleague has continued your training run. You want to check three things before using the result.

1. Did the worker sign an update to **this exact file**, including the parent's signature?
2. Did the worker agree to your training settings and, optionally, the rules for this task?
3. Does the requested continuation produce every byte of the submitted parameters and optimizer state?

`boros submit` packages a signed checkpoint with a signed answer to the first two questions. `boros verify-submission` checks both records and replays the arithmetic before it prints the new SHA-256. A regular [resume](runtime.md#sign-and-resume) still works when you only need the checkpoint.

## Try it locally

[Build the CPU runtime](runtime.md#build-once) and activate a Python environment with [cryptography](../boros_run/requirements.txt) installed. Run the following blocks from the repository root using the same shell. The example gives each participant a different local signing key.

```sh
set -eu
b="$run/cpu/bin/boros"
keys="$run/cpu/bin/boros-run"
data=examples/csv/train.csv
"$keys" keygen "$run/author"
"$keys" keygen "$run/worker"
owner="$run/author/public.hex"
worker="$run/worker/public.hex"

parent="$run/start.bnet"
head=$("$b" train "$data" --outputs 1 --seed 0 --epochs 4 --lr .25 \
    --sign-with "$run/author" --out "$parent")
context=$(printf '%s\n' 'line-fit / round 1 / one more epoch' | sha256sum | cut -d ' ' -f 1)
```

The worker needs the original data, current checkpoint, expected parent digest, trusted parent public key and agreed settings. In this example both participants hash the same short description, including the final newline. An application can use a digest of its exact task description and unique round identifier. Omit `--context` on both sides if the task has no external context.

```sh
"$b" submit "$parent" "$data" --owner "$owner" --expect "$head" \
    --context "$context" --epochs 1 --sign-with "$run/worker" --out "$run/answer"
```

Send the two files in `answer/`. Keep the signing directory private. The recipient must already know the authorized worker's public key, task, settings and latest parent digest through an independently trusted channel.

```sh
accepted=$("$b" verify-submission "$parent" "$data" --owner "$owner" --expect "$head" \
    --context "$context" --epochs 1 --worker "$worker" --submission "$run/answer")
"$b" predict "$run/answer/candidate.bnet" examples/csv/predict.csv \
    --owner "$worker" --expect "$accepted"
```

The predictions are `2.90625` and `-0.96875`. Repeat the verification with `--epochs 2` to see the receiver reject the request. The worker signed **one** extra epoch. A failed check exits with a nonzero status and prints no new digest to standard output.

For a second handoff, use `answer/candidate.bnet` as the parent, `accepted` as its digest and `worker` as its owner key. Store the accepted file and public key as well as their identities. A digest alone cannot restore a model.

## Python

Run this equivalent example in the same shell with the variables above. Choose a fresh output directory for each submission.

```sh
export BOROS_BIN_DIR="$run/cpu/runtime"
python3 -B - "$run" "$head" "$context" <<'PY'
from pathlib import Path
import sys
from boros import load, submission
from boros.data import csv_training

root = Path(sys.argv[1])
parent = root / "start.bnet"
worker = root / "worker/public.hex"
x, y = csv_training("examples/csv/train.csv", 1, False)
request = dict(expect=sys.argv[2], context=sys.argv[3],
               owner=root / "author/public.hex", epochs=1)
answer = root / "python-answer"
submission.submit(parent, x, y, out=answer, sign_with=root / "worker", **request)
head = submission.verify(parent, x, y, submission=answer, worker=worker, **request)
model = load(answer / "candidate.bnet", owner=worker, expect=head)
print(model.predict([[1], [-1]]))
PY
```

You can also pass a single training CSV path in place of `x, y`. The arguments `epochs`, `lr`, `batch_size` and `shuffle_seed` have the [same meanings as in fit](runtime.md#learn-xor-in-python). Pass the agreed values to both functions. A signed parent requires `owner`. For an unsigned parent omit `owner` and supply the independently trusted `expect` digest. A worker must sign the result in both cases.

## What gets checked

- `candidate.bnet` is a signed `BOROSNET1` or `BOROSNET2` checkpoint. The candidate must use the same initialization, architecture, scale, loss and optimizer configuration as its pinned parent. V2 replay includes every velocity or moment and continues the bias-correction step counter.
- `submission.json` is a canonical `BOROSSUB1` record signed by the same key in a distinct Ed25519 message domain. It contains the parent and candidate file digests, worker public key, context and exact phase settings. The learning rate uses Python's hexadecimal float representation.
- The [receiver](../boros/submission.py) checks the model configuration, ordered training data digest and full training schedule. It handles a phase that merges into the previous phase and distinguishes positive and negative zero learning rates.
- The receiver replays the parent from initialization and checks the agreed continuation starting at the parent's epoch offset. [Rattle executables](verification.md) check the numerical work. Python handles the file formats, signature checks, schedule construction, data preparation and orchestration.
- A signature establishes what the key holder signed. Replay establishes that these inputs produce the claimed parameters. Neither establishes who performed the work, the time spent, or an increase in accuracy. Compare checkpoints separately on agreed [evaluation data](runtime.md#check-class-labels).

The receiver returns a candidate digest without changing your current head. If several workers start from the same parent, each can produce a valid submission. Decide which to accept, then check that the current parent and task are still the expected ones when recording the new head. Applications must track accepted submissions and handle repeated, stale and competing proposals themselves.

See the [tests](../check/submission.py) for a correctly signed wrong result, a wrong parent containing a one-bit edit, two differently signed copies of the same model and other rejection cases.
