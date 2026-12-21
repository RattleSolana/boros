# Train and replay a network

For a first project with just Python, see the [starter guide](starter.md). For the native runtime, use the `boros` command or import `Sequential` from Python. Both interfaces call the same proof-enabled x86 executables. You need Python 3.11+ and Linux x86-64 with AVX2. The core workflow uses the Python standard library. Signed checkpoints also need [cryptography](../boros_run/requirements.txt).

[Setup](#build-once) · [Python](#learn-xor-in-python) · [CSV](#train-from-csv) · [Signing](#sign-and-resume) · [Worker submissions](submissions.md) · [Replay](#what-replay-checks) · [Limits](#limits)

## Build once

From the repository root with the [pinned compiler](../README.md#run-the-proof), run

```sh
run=$(mktemp -d)
sh scripts/build-runtime.sh "$RATTLE" "$run/cpu"
b="$run/cpu/bin/boros"
"$b" doctor
```

The build checks the compiler digest and compares the executables with their Rattle verdicts and pinned SHA-256 values. `doctor` checks every installed program, including the [graph engine](autograd.md) and the tools for [signed Linear assignments](../boros_run/README.md).

The destination must be new. Omit the destination to use the build directly from the repository with `python3 -B -m boros`. When testing an existing full check, you can assemble a kit without rebuilding.

```sh
python3 -I -B scripts/package-runtime.py --verified "$run/artifacts/verified" "$run/second"
```

Copy the **whole directory** to another compatible host with Python and GNU coreutils. No compiler is needed there. Verify its origin independently. In the copied directory run `sha256sum -c SHA256SUMS` and `bin/boros doctor`. The bundled manifest detects accidental changes. Anyone with permission to replace the kit could also replace its manifest. Leave `BOROS_BIN_DIR` unset unless you intend to select a separate trusted directory of pinned programs.

## Install an offline wheel

A build host needs the [pinned Rattle checkout](../README.md#run-the-proof). Once the checked executables exist, the package build uses only Python 3.11+ and its standard library. From a clean source tree after the build, run

```sh
python3 -I -B scripts/boros_wheel.py dist
sha256sum dist/*.whl
```

Alternatively, use `python3 -I -B scripts/boros_wheel.py dist --verified "$run/verified"` with the verified directory from `scripts/check.sh`. The builder requires every executable to match its source pin. It refuses an unexpected axiom list and preserves existing wheels. The local [PEP 517 backend](https://peps.python.org/pep-0517/) also supports `python3 -m pip wheel --no-index --no-deps .` after the same build.

Transfer the wheel to another AVX2 x86-64 Linux machine. Check its digest against a trusted copy and install it from an otherwise empty directory containing that one wheel.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps ./*.whl
.venv/bin/boros doctor
.venv/bin/python -I -c 'import boros; print(boros.__version__)'
```

The wheel includes Python modules, the CLI, example helpers, runtime executables, verdict pins, compiler identity, license and notices. It contains no dataset, keys, trained checkpoints or build paths. `doctor` checks every shipped executable, including the two programs for Linear worker assignments. Install the optional signing dependency from [requirements.txt](../boros_run/requirements.txt) to use signed checkpoints and `boros-run`. Standard training and verification work offline without PyTorch, NumPy, Rust or Rattle installed.

To exercise the package tests with pip 22.3 or newer, run `python3 -B check/wheel.py`. The test compares two independent builds, checks the [wheel records](https://packaging.python.org/en/latest/specifications/binary-distribution-format/), installs into a clean temporary environment, resumes training across processes, verifies the result, rejects changed executables and uninstalls the wheel.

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
- `fit` defaults to one additional epoch. Defaults for the original squared-error model are `lr=0.01`, `batch_size=64` and `shuffle_seed=1709`. Later calls inherit the last settings. Use `shuffle_seed=None` for the original order. This model uses the gradient of summed squared error with rate `lr / actual_batch_rows`, including the final short batch. For two rows, `lr=0.25` here gives the same per-update rate as `0.125` in the [Rattle workflow](../examples/workflow/README.md).

## Dense v2

Select an optimizer, a non-default loss or a width above 64 to use the [wide Rattle programs](../examples/dense_net/README.md). The classic small model remains compatible with existing BOROSNET1 files. This example trains a classifier and saves all its AdamW moments.

```python
from boros import Sequential, load, optim

x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]
start = Sequential(2, 80, 2, classifier=True, loss="cross_entropy",
                   optimizer=optim.AdamW(lr=0.02))
first = start.fit(x, y, epochs=25)
head = first.save("first.bnet")
end = load("first.bnet", expect=head).fit(x, y, epochs=30)
assert end.verify(x, y)
assert end.state_bytes == start.fit(x, y, epochs=55).state_bytes
assert end.predict(x) == y
print(end.predict_proba(x))
```

`optimizer` configures the initial learning rate and the update rule. An explicit `fit(lr=...)` changes the rate for that phase. Later calls inherit the latest rate, batch size and shuffle seed. Optimizer coefficients stay fixed. The last batch uses its actual row count.

| Setting | Meaning |
| --- | --- |
| `optim.SGD(lr=0.01, momentum=0.0)` | SGD with an optional velocity for every weight and bias |
| `optim.Adam(lr=0.001, betas=(0.9, 0.999), eps=1e-8)` | Two moments per parameter, step-dependent bias correction, epsilon outside the square root |
| `optim.AdamW(..., weight_decay=0.01)` | Adam with decoupled decay on weights and biases |
| `loss="squared_error"` | Squared error summed over outputs and averaged over the batch |
| `loss="mse"` | Squared error averaged over all rows and outputs |
| `loss="cross_entropy"` | Softmax cross-entropy averaged over rows. Requires `classifier=True` and integer labels |

`predict_proba` and `log_softmax` apply stable normalization to the last dimension. For cross-entropy, `evaluate` adds the mean negative log probability of the true class. SSE and MSE compare the raw outputs to the targets. The host aggregates metrics. `parameters` contains just the value bytes for a v2 model. `state_bytes` also includes all optimizer slots.

To reuse a dataset, call `data = model.prepare(x, y)` once. The result works with `model.fit(data)`, `trained.verify(data)`, `trained.diagnose(data)` and `trained.evaluate(data)`. It snapshots mutable inputs, validates rows and caches the digest. For eligible dense v2 requests it also caches the packed table, up to 96 MiB. Reuse requires matching input/output widths, task, scale and data encoding. The optimizer and hidden widths can change between experiments. A checkpoint still requires the original ordered rows to resume. Expanded replay builds fresh batches from the snapshot.

On Linux the dense trainer can write the header, model, data and schedule directly to an anonymous file. Uncached indexed data is interleaved in blocks of at most 1,024 rows, aiming for 512 KiB per block. A request larger than 96 MiB or unavailable anonymous storage uses a pipe. Fallback is possible only before launching the program. Both transports send the same bytes.

With `scale=255`, a contiguous two-dimensional unsigned-byte buffer such as a NumPy uint8 image array stays packed until Rattle divides its entries by 255. Other arrays follow the ordinary binary64 path. For replay supply the same ordered rows and encoding. A packed image matrix and an equivalent list of already converted values have different data identities.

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

For classification, try `--classes 10 --hidden 128 --loss cross_entropy --optimizer adamw`. The alternatives are `--optimizer adam` or `--optimizer sgd --momentum 0.9`. Use `--probabilities` or `--log-probabilities` with `predict` for normalized outputs.

For the line example expect `2.8125` and `-0.9375`, with summed squared error `0.0390625`. `train` and `resume` print only the SHA-256 of the new file to stdout. Progress goes to stderr. Each output requires a new filename. A checkpoint stores the architecture, initialization seed, input scale, ordered dataset digest, training phases and exact parameter bytes. Keep your data for future replay. The checkpoint omits the raw rows.

## Check class labels

`boros predict` uses the [CLS1 classifier](../examples/classify_net/README.md) for legacy classifiers and [DPR2](../examples/dense_net/README.md) for v2. `boros assess` gives the number correct using the same executable and a labeled CSV. For the XOR model above, you can call it from Python.

```python
from boros.classification import classify, assess

assert classify(final, x) == y
assert assess(final, x, y) == {"rows": 4, "correct": 4, "accuracy": 1.0}
```

These functions request the winning classes directly from Rattle. `assess` checks the returned counts against those classes and adds the counts on the host. `model.predict` also requests checked labels. `model.evaluate` computes its metrics from checked scores on the host. Use `verify` separately to check training.

## Reproduce MNIST

Run `"$b" mnist --data "$run/mnist-data" --out "$run/mnist" --download` to train, save, resume and replay the [784 → 128 → 10 network](../examples/mnist/README.md). Omit `--download` when the directory already contains the four pinned gzip files. Use `from boros.datasets import mnist` to load the same splits from Python.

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

For BOROSNET2, a 9-byte ASCII magic and a little-endian u32 metadata length precede a canonical JSON record and raw state bytes. The record binds the model settings, optimizer, loss, training data digest, complete schedule, update count and SHA-256 of the state. The public digest covers the entire file. Loading rejects invalid state sizes, nonfinite or out-of-range entries, negative second moments and mismatched update counts.

Python reconstructs the seed, shuffle, reduction and bias-correction schedule. The [DTR2 trainer and DVR2 verifier](../examples/dense_net/README.md) check the numerical transitions on that request. On continuation the step counter resumes at the number of completed updates. For shuffled tables of up to 65,535 rows training uses PRM1 and replay independently rebuilds the order. Larger tables and `verify(..., expanded=True)` materialize just the selected rows in each chunk. On a multi-request run the host passes the returned bytes to the next checked program. DIF2 reports differences down to the weight, bias, velocity, first moment or second moment.

For BOROSNET1 the steps are as follows.

1. Python re-creates the starting parameters, checks the ordered, scaled, binary64 training rows against their digest and expands the epoch schedule. Different CSV spellings of the same numerical values can agree.
2. Training uses [IDX1](../examples/indexed_fit/README.md) when it fits and saves input bytes. The [PRM1 shuffle](../examples/permutation/README.md) generates the indices for shuffled indexed runs. Otherwise the host streams ordinary FIT1 batches in bounded chunks.
3. Replay independently regenerates the ordered row indices in Python. The [IVR1 verifier](../examples/indexed_verify_net/README.md) checks all proposed parameter bytes against a single indexed request when it fits and saves space. Use `model.verify(x, y, expanded=True)` or `boros verify model.bnet train.csv --expanded` to force explicit batches. In this path each earlier chunk runs through [FIT1](../examples/sequential_fit/train_net/src/main.rt). The [SEQ1 verifier](../examples/sequential_fit/verify_net/src/main.rt) checks the final transition against **all** submitted parameter bytes.
4. `diagnose` uses expanded replay with [DIF1](../examples/sequential_fit/diff_net/README.md) for the last chunk. Rattle computes the difference mask. Python labels bytes with the layer and parameter. The command exits 0 for equality, 1 for a reported difference and 2 for invalid input or a failed operation. `--limit 0` counts changes without listing locations. Diagnosis leaves the model's verification state unchanged.

The [proof contracts](verification.md) cover specified computations and byte streams. Trust in the host, its orchestration, the dataset, the agreed recipe, the keys and the latest digest is separate. A matching result shows the supplied computation reaches those bytes. It does not reveal which machine ran it, who performed it or whether another history reached the same state.

## Limits

| Item | Limit |
| --- | --- |
| Dense layers and widths | 1–64 layers, widths 1–4,096 in v2 and 1–64 in v1. At least 2 outputs for classification |
| Mini-batches | 1–4,096 rows in v2 and 1–64 in v1, including a short final batch |
| Host records | Up to 1,048,576 rows, 1,048,576 total epochs, 4,194,304 total updates and 4,096 phases |
| Files | 64 MiB CSV. Up to 192 MiB state plus 8 MiB metadata in v2, 8 MiB total in v1. Use new output paths on a filesystem supporting hard links |
| Numeric format | Binary64 with [range checks](api.md), including intermediate values |
| Execution | CPU only, 300 seconds per program invocation, available memory and disk can limit a run further |

The host loads input rows in memory. A shape inside these bounds can still exceed the numerical range or hit a resource limit. A v2 request including its claim must fit 512 MiB. The standalone [momentum example](../examples/momentum_fit/README.md) uses a separate format.
