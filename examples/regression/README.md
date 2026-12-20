# Regression with a checked checkpoint round trip

This proof-enabled x86-64 Linux program fits `y = 2x + 1` at `x = [1, -1]`. The learning rate is 1/8 and the loss is the sum of squared residuals. With zero starting parameters, the two gradients decouple and each step halves the remaining error in each parameter.

| Update | Weight | Bias | Squared error |
| --- | ---: | ---: | ---: |
| Initial | 0 | 0 | 10 |
| 4 | 1.875 | 0.9375 | 0.0390625 |
| 5, after reload | 1.9375 | 0.96875 | 0.009765625 |

The [program](src/main.rt) checks the fourth-step prediction, encodes a 26-byte `BOROSLN1` checkpoint, reads it back from memory and checks the fifth step. It also covers a bias-only model, zero steps, invalid dimensions, a negative rate, an invalid gradient and rejection after a valid first step. The [proof](proofs/Lib.antt) uses the encoder's round-trip guarantee to discharge the decoder's success condition.

Run from the project root with the [pinned tools](../../README.md).

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/regression
./bazel-bin/examples/regression/regression && echo 'regression passed'
```

The program is silent on success. Its exit value is proved to be zero. The [Linear example](../linear/README.md) separately exercises ordinary files.
