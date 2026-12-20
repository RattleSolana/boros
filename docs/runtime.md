# Train and replay a network

Use the `boros` command or import `Sequential` from Python. Both interfaces call the same proof-enabled x86 executables. You need Python 3.11+ and Linux x86-64 with AVX2. The core workflow uses the Python standard library. Signed checkpoints also need [cryptography](../boros_run/requirements.txt).

[Setup](#build-once) · [Python](#learn-xor-in-python) · [CSV](#train-from-csv) · [Signing](#sign-and-resume) · [Worker submissions](submissions.md) · [Replay](#what-replay-checks) · [Limits](#limits)

## Build once

From the repository root with the [pinned compiler](../README.md#run-the-proof), run

```sh
run=$(mktemp -d)
sh scripts/build-runtime.sh "$RATTLE" "$run/cpu"
b="$run/cpu/bin/boros"
"$b" doctor
```

The build checks the compiler digest, compares ten binaries with their Rattle verdicts and checks the pinned SHA-256 values. `doctor` checks the eight programs used by the network and classification interfaces. The other two programs serve [signed Linear assignments](../boros_run/README.md).

The destination must be new. Omit the destination to use the build directly from the repository with `python3 -B -m boros`. When testing an existing full check, you can assemble a kit without rebuilding.

```sh
python3 -I -B scripts/package-runtime.py --verified "$run/artifacts/verified" "$run/second"
```

Copy the **whole directory** to another compatible host with Python and GNU coreutils. No compiler is needed there. Verify its origin independently. In the copied directory run `sha256sum -c SHA256SUMS` and `bin/boros doctor`. The bundled manifest detects accidental changes. Anyone with permission to replace the kit could also replace its manifest. Leave `BOROS_BIN_DIR` unset unless you intend to select a separate trusted directory of pinned programs.

## Learn XOR in Python

Run from the checkout after building, or from a trusted copy of the kit.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from boros import Sequential, load

x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]
start = Sequential(2, 8, 2, classifier=True)
first = start.fit(x, y, epochs=80, lr=0.1)

with TemporaryDirectory() as folder:
    path = Path(folder) / "xor.bnet"
    head = first.save(path)
    restored = load(path, expect=head)
    final = restored.fit(x, y, epochs=120)

assert final.verify(x, y)
assert final.parameters == start.fit(x, y, epochs=200, lr=0.1).parameters
print(final.predict(x))                 # [0, 1, 1, 0]
print(final.evaluate(x, y)["accuracy"])  # 1.0
```

This example checks learning on the four training rows. Use a separate test set for an estimate of generalization.

- `Sequential(2, 8, 2)` connects two inputs to eight hidden units and two outputs. ReLU follows each hidden layer. The last layer is linear. Every call to `fit` returns a new model.
- `classifier=True` converts an integer label to a one-hot target. `scores` returns raw outputs. `predict` chooses the first maximum in each row. Regression expects target rows such as `[[3], [-1]]` and returns a matrix.
- `evaluate` measures sum of squared errors and mean squared error over all output values. Classifiers also report the number correct and accuracy. The host computes these metrics.
- `seed` defaults to 12345. Initialization uses a deterministic sequence scaled by the inverse square root of the input width for each layer, with zero biases. Use `seed=0` for a zero-initialized single layer. `scale` divides inputs during both fitting and inference.
- `fit` defaults to one additional epoch. Initial defaults are `lr=0.01`, `batch_size=64` and `shuffle_seed=1709`. Later calls inherit the last settings. Use `shuffle_seed=None` for the original order. Each update uses the gradient of summed squared error with rate `lr / actual_batch_rows`, including the final short batch. For two rows, `lr=0.25` here gives the same per-update rate as `0.125` in the [Rattle workflow](../examples/workflow/README.md).

## Train from CSV

Use headerless numeric CSV with no quotes, missing fields or empty lines. Put input columns first. Use `--outputs N` for N target columns or `--classes N` for one label column with integer values from 0 to N−1. Prediction files contain only features.

```sh
head=$("$b" train examples/csv/train.csv --outputs 1 --seed 0 --lr .25 \
    --epochs 4 --out "$run/line.bnet")
"$b" inspect "$run/line.bnet" --expect "$head"
"$b" verify "$run/line.bnet" examples/csv/train.csv --expect "$head"
"$b" predict "$run/line.bnet" examples/csv/predict.csv
"$b" evaluate "$run/line.bnet" examples/csv/train.csv
"$b" resume "$run/line.bnet" examples/csv/train.csv --out "$run/next.bnet"
```

Expect `2.8125` and `-0.9375`, with summed squared error `0.0390625`. `train` and `resume` print only the SHA-256 of the new file to stdout. Progress goes to stderr. Each output requires a new filename. A checkpoint stores the architecture, initialization seed, input scale, ordered dataset digest, training phases and exact parameter bytes. Keep your data for future replay. The checkpoint omits the raw rows.

## Check class labels

`boros predict` uses the [CLS1 classifier](../examples/classify_net/README.md) for classification unless you request raw `--scores`. `boros assess` gives the number correct using the same executable and a labeled CSV. For the XOR model above, you can call it from Python.

```python
from boros.classification import classify, assess

assert classify(final, x) == y
assert assess(final, x, y) == {"rows": 4, "correct": 4, "accuracy": 1.0}
```

These functions request the winning classes directly from Rattle. `assess` checks the returned counts against those classes and adds the counts on the host. The existing `model.predict` and `model.evaluate` Python methods select labels on the host from the checked raw scores. Use `verify` separately to check training.

## Reproduce the digit experiment

```sh
"$b" digits --out "$run/digits"
"$b" verify "$run/digits/trained.bnet" "$run/digits/train.csv"
"$b" evaluate "$run/digits/trained.bnet" "$run/digits/test.csv"
"$b" assess "$run/digits/trained.bnet" "$run/digits/test.csv"
```

`digits` downloads and checks the [UCI archive](https://doi.org/10.24432/C50P49). Use `--archive /path/to/optdigits.zip` to supply a local copy. It trains to epoch 40, saves `first.bnet` and replays those updates before continuing to epoch 120. It verifies `trained.bnet`, compares it to an uninterrupted fit and checks the held-out scores. An [intentional one-bit edit](one-bit.md) creates a second, invalid model named `deliberately-wrong.bnet`. Do not use that file for training.

The [offline viewer](../examples/classify/README.md#explore-the-model-in-your-browser) is `digits.html`. It embeds the model and test split. `evidence.json` includes the expected and submitted parameter digests, test metrics, file hashes, the effect on scores and predictions, and the exact difference. These are reproducible host measurements. Independently verify claims before trusting a copied report.

For the signed variant, install the optional dependency below, then use `"$b" digits --handoff --out "$run/with-workers"`. This repeats the run with three local workers and checks that a correctly signed numerical error still fails. Demo keys and signed receipts live only in temporary directories.

## Sign and resume

Install the optional dependency in a Python virtual environment. These commands simulate a sender and recipient locally. Keep the signing directory private. Transfer only the signed checkpoint and supply the trusted public key and expected digest through independently authenticated channels. Retain the latest accepted digest separately so an older signed checkpoint cannot silently replace it.

```sh
python3 -m pip install -r boros_run/requirements.txt
"$run/cpu/bin/boros-run" keygen "$run/signer"
pub="$run/signer/public.hex"
signed=$("$b" train examples/csv/train.csv --seed 0 --outputs 1 --lr .25 \
    --epochs 4 --sign-with "$run/signer" --out "$run/signed.bnet")
"$b" verify "$run/signed.bnet" examples/csv/train.csv --owner "$pub" --expect "$signed"
"$b" resume "$run/signed.bnet" examples/csv/train.csv --owner "$pub" --expect "$signed" \
    --sign-with "$run/signer" --out "$run/signed-next.bnet"
```

The same options in Python are `model.save(path, sign_with=key_directory)` and `load(path, owner=public_key_path, expect=head)`. Loading a signed file needs both the trusted owner and the pinned digest. Saving its continuation requires signing. A new worker may use a different key if the recipient expects that worker. Unsigned checksums alone offer no sender authentication.

Try the [three-worker example](../examples/handoff/README.md) to check the expected worker, model, row order, training schedule and signed result at each handoff. It includes a correctly signed but numerically wrong claim.

For an explicit link between the exact parent file and the new checkpoint, [submit and check a signed continuation](submissions.md). You can also bind a task digest so the recipient can distinguish otherwise identical requests.

## What replay checks

`load` validates the record and parameter layout. `inspect`, `predict`, `assess` and `evaluate` can read a model before checking its training history. Call `verify` before accepting a training claim. A loaded trained model undergoes replay before further fitting. Successful verification can be reused on that immutable Python object. A new load starts with its own check pending.

1. Python re-creates the starting parameters, checks the ordered, scaled, binary64 training rows against their digest and expands the epoch schedule. Different CSV spellings of the same numerical values can agree.
2. Training uses [IDX1](../examples/indexed_fit/README.md) when it fits and saves input bytes. The [PRM1 shuffle](../examples/permutation/README.md) generates the indices for shuffled indexed runs. Otherwise the host streams ordinary FIT1 batches in bounded chunks.
3. Replay independently regenerates the ordered row indices in Python. The [IVR1 verifier](../examples/indexed_verify_net/README.md) checks all proposed parameter bytes against a single indexed request when it fits and saves space. Use `model.verify(x, y, expanded=True)` or `boros verify model.bnet train.csv --expanded` to force explicit batches. In this path each earlier chunk runs through [FIT1](../examples/sequential_fit/train_net/src/main.rt). The [SEQ1 verifier](../examples/sequential_fit/verify_net/src/main.rt) checks the final transition against **all** submitted parameter bytes.
4. `diagnose` uses expanded replay with [DIF1](../examples/sequential_fit/diff_net/README.md) for the last chunk. Rattle computes the difference mask. Python labels bytes with the layer and parameter. The command exits 0 for equality, 1 for a reported difference and 2 for invalid input or a failed operation. `--limit 0` counts changes without listing locations. Diagnosis leaves the model's verification state unchanged.

The [proof contracts](verification.md) cover specified computations and byte streams. Trust in the host, its orchestration, the dataset, the agreed recipe, the keys and the latest digest is separate. A matching result shows the supplied computation reaches those bytes. It does not reveal which machine ran it, who performed it or whether another history reached the same state.

## Limits

| Item | Limit |
| --- | --- |
| Dense layers and widths | 1–64 layers, 1–64 values per row per layer, at least 2 outputs for classification |
| Mini-batches | 1–64 rows, including a short final batch |
| Host records | Up to 1,048,576 rows, 1,048,576 total epochs, 4,194,304 total updates and 4,096 phases |
| Files | 64 MiB input CSV, 8 MiB checkpoint, new output on a filesystem supporting hard links |
| Numeric format | Binary64 with [range checks](api.md), including intermediate values |
| Execution | CPU only, 300 seconds per program invocation, available memory and disk can limit a run further |

The host loads input rows in memory. A shape inside these bounds can still exceed the numerical range or hit a resource limit. The `.bnet` workflow uses SGD. The [momentum example](../examples/momentum_fit/README.md) has its own state format.
