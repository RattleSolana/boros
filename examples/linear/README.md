# Train a Linear model and reload its parameters

On x86-64 Linux, use the pinned Rattle checkout with its compiler already bootstrapped. Run these commands from the Boros root.

```sh
run=$(mktemp -d)
sh examples/linear/build.sh "$RATTLE" "$run/linear-example"
"$run/linear-example" "$run/model.bin"
```

The program fits `y = 2x` on the three rows [1, 2, 3] starting from zero weights and bias. It takes 100 full-batch steps at rate 0.01 on the sum of squared errors. It saves a new checkpoint, reopens it and prints the predictions of the restored model.

```text
predictions: [2.2002089434048204, 4.042964651821794, 5.885720360238769]
```

The example only creates a new file. A repeat with the same path reports a save error and leaves the earlier checkpoint intact. A failed write may leave a partial file. Use an ordinary file in a directory you control. Exit status 2 means incorrect arguments and status 1 means a training or file error.

The [checked API](../../docs/api.md) accepts CPU tensors with dimensions in 0 through 64 and values of magnitude at most 2^500. A Linear layer requires a nonempty output width and parameters bounded by 2^200. The call to `try_fit` checks inputs, targets and updated parameters against that tighter limit, and checks the learning rate is between zero and 2^200. Errors leave the source layer unchanged. The latest trained model is returned by value, so assign the result back to the variable.

This example uses the experimental `nn` API and unproved file handling. The [typed workflow](../workflow/README.md) uses the proof-enabled `boros` API. See [the proof-enabled regression example](../regression/README.md) for the separately checked numerical core and in-memory checkpoint round trip.
