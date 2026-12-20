# Train from a CSV file

This [experimental CLI](src/main.rt) runs on x86-64 Linux. It uses the unproved build of Boros. The [proof-enabled regression](../regression/README.md) covers the corresponding training arithmetic and the in-memory checkpoint in a separate executable.

The two observations in [train.csv](train.csv) follow `y = 2x + 1`. Start in the project root, set `RATTLE` as in the [quick start](../../README.md), then run

```sh
run=$(mktemp -d)
sh examples/csv/build.sh "$RATTLE" "$run/boros"
"$run/boros" fit examples/csv/train.csv 1 4 0.125 "$run/first.bin"
"$run/boros" inspect "$run/first.bin"
"$run/boros" predict "$run/first.bin" examples/csv/predict.csv
"$run/boros" resume "$run/first.bin" examples/csv/train.csv 1 0.125 "$run/next.bin"
"$run/boros" inspect "$run/next.bin"
```

The first `1` after the CSV path selects one target column. Four full-batch updates at rate 0.125 give a weight of 1.875 and bias of 0.9375. The two predictions are 2.8125 and −0.9375. The fifth update starts from the saved parameters.

| Step | Weight | Bias | Summed squared error |
| --- | ---: | ---: | ---: |
| 0 | 0 | 0 | 10 |
| 4 | 1.875 | 0.9375 | 0.0390625 |
| 5 | 1.9375 | 0.96875 | 0.009765625 |

## Use your own data

```text
boros fit TRAIN.csv OUTPUTS STEPS RATE NEW.bin
boros resume IN.bin TRAIN.csv STEPS RATE NEW.bin
boros predict IN.bin X.csv
boros inspect IN.bin
```

- Use headerless, unquoted numeric fields. Spaces around fields and CRLF line endings are accepted. Keep each file within 1 MiB and use 1–64 rows of equal width.
- Put 1–64 input columns first, followed by 1–64 target columns. For prediction supply only the input columns. Each output line contains one comma-separated prediction row.
- `fit` starts all parameters at zero. `resume` reads the dimensions from a checkpoint. Both print the summed squared error before and after training. `inspect` prints dimensions, row-major weights and bias.
- Use a new checkpoint path. Existing files are preserved. A failed write may leave a partial new file. Only use trusted ordinary files. The [API guide](../../docs/api.md) describes the numerical limits and format.
- Use `--help` for usage. Exit code 2 reports invalid arguments. Exit code 1 reports an I/O, data or model error.

Run `python3 check/csv_cli.py "$run/boros"` for the [black-box tests](../../check/csv_cli.py). They compare real executions with independent calculations and a binary decoder.
