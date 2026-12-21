# Use the command line

## Use your own data

For regression, put one or more target columns after the features in a headerless numeric CSV. Build the [portable runtime](runtime.md#build-once), train on the example rows and check the result.

```sh
run=$(mktemp -d)
sh scripts/build-runtime.sh "$RATTLE" "$run/cpu"
b="$run/cpu/bin/boros"
head=$("$b" train examples/csv/train.csv --outputs 1 --seed 0 --lr .25 --epochs 4 --out "$run/line.bnet")
"$b" verify "$run/line.bnet" examples/csv/train.csv --expect "$head"
"$b" predict "$run/line.bnet" examples/csv/predict.csv
"$b" resume "$run/line.bnet" examples/csv/train.csv --out "$run/next.bnet"
```

This prints predictions of `2.8125` and `-0.9375` before the last update. Use `--classes N` for classification, with an integer label in the last column. See [input formats, examples and limits](runtime.md#train-from-csv).

## Recognize handwritten digits

Use the [portable runtime](runtime.md#build-once) to reproduce the [one-bit experiment](one-bit.md). With the [pinned compiler](../README.md#run-the-proof) available, run

```sh
run=$(mktemp -d)
sh scripts/build-runtime.sh "$RATTLE" "$run/cpu"
"$run/cpu/bin/boros" digits --out "$run/digits"
```

Open `digits.html` in the new directory to draw a digit, inspect hidden units and browse all 65 mistakes offline. `evidence.json` records the checks and file digests. Add `--handoff` to repeat the experiment with [three local signing workers](../examples/handoff/README.md) after installing [cryptography](../boros_run/requirements.txt). Use `--archive /path/to/optdigits.zip` for an offline run.

The 64 → ReLU(64) → 10 classifier learned from 3,823 images and got **1,732 of 1,797 held-out digits right (96.38%)**. The command checks the [UCI Optdigits](https://doi.org/10.24432/C50P49) archive, trains for 40 epochs, resumes for 80 and replays **7,200 updates**. All 38,500 parameter bytes match uninterrupted training and the [experimental autodiff program](../examples/classify/README.md). Rattle checks the training and inference programs. The [checked classifier](../examples/classify_net/README.md) selects the winning label for each row and counts matches per batch. The host totals the counts and reports accuracy.

UCI Optdigits by E. Alpaydin and C. Kaynak (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
