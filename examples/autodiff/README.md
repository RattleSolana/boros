# Learn a line using autodiff and Adam

The [example](src/main.rt) fits `y = 2x + 1` on five examples from −2 through 2. It starts from weight and bias zero, takes 250 Adam updates at rate 0.05 and prints the final parameters and the sum of squared errors. The example and differentiation engine are experimental and unproved.

From the project root on x86-64 Linux with the [pinned tools](../../README.md), run

```sh
run=$(mktemp -d)
sh scripts/build-crate.sh "$RATTLE" "$run/fit" baseline fit examples/autodiff/src/main.rt
"$run/fit"
```

Expected output with the pinned baseline compiler

```text
weight 2.00000554928582
bias 1.0000001397825466
sse 0.00000000030804342694119676
```

Inputs and targets are constants. The weight and bias are variables. `backward_inputs` differentiates the scalar loss, keeping the gradients for those two variables. The loop clears the tape before each forward pass so that earlier batches do not accumulate. See the [API guide](../../docs/api.md) for graph lifetimes and numerical guards. [The gradient test](../../check/autodiff.py) compares with central finite differences and optionally PyTorch.
