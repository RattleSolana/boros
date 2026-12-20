# How fast can we train the digit classifier?

On a single CPU thread, all four training paths predicted the same digit on every held-out image. They classified **1,732 of 1,797 correctly (96.38%)**. PyTorch with explicit gradients finished first. Boros’s experimental tape had **1.55× the throughput of PyTorch autograd**. The proof-enabled Boros trainer reproduced the published model byte for byte in **869 ms**, including input preparation.

[Raw timings and numerical errors](results.json) · [Runner](run.py) · [Scalar evaluation](comparison.py) · [Offline audit](validate.py) · [Try the classifier](../../examples/classify/README.md)

## From training CSV to checkpoint

Each time covers 120 epochs, 7,200 updates and a new 38,512-byte `BOROSDG1` checkpoint. Times are medians in milliseconds over 20 rounds. The middle 50% uses inclusive quartiles. Smaller is faster.

| Training path | Total | Middle 50% | Host preparation | Updates or executable | Save |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch, explicit gradients | **478.955** | 475.896–485.478 | 157.946 | 319.661 | 0.127 |
| Boros tape, `--unproved` | 541.206 | 540.859–541.715 | included | entire CLI | included |
| PyTorch autograd | 839.091 | 826.771–857.039 | 166.387 | 670.744 | 0.131 |
| Boros FIT1, proof-enabled | 869.003 | 868.019–870.610 | 220.767 | 647.838 | 0.107 |

The throughput ratio divides the peer's median time by the Boros median. The tape reached 1.5× PyTorch autograd throughput in 19 of 20 paired rounds. Explicit PyTorch beat both Boros paths in every round. FIT1 beat PyTorch autograd in one round. These results apply to this model, recipe and CPU. The [small linear benchmark](../compiled/README.md) measures a different workload.

**Replay costs another pass.** Starting with the training CSV and published checkpoint, the separate [SEQ1 verifier](../../examples/sequential_fit/verify_net/src/main.rt) took **868.691 ms** (867.448–869.854), including 221.075 ms of host preparation and 647.611 ms in the executable. It replayed all 7,200 updates and accepted all 38,500 layer bytes. The training times exclude this optional replay.

## What each path does

The fixed [Optdigits recipe](../../examples/sequential_fit/digits.py) uses 3,823 training images, 64 input features, 64 hidden units with ReLU and ten linear scores. All paths use binary64, identical initial parameters, pixel counts divided by 16, one-hot labels and the same deterministic shuffle for each epoch. Each epoch has 59 batches of 64 and one of 47. SGD uses summed squared error and a rate of `0.0625 / batch_rows`.

- **FIT1.** The Python host reads the CSV, initializes weights and serializes all batches to a 271,710,828-byte temporary file. The [trainer](../../examples/sequential_fit/train_net/src/main.rt) reads and validates the entire packet, materializes the batches, applies the updates and emits the trained layers. The host adds a 12-byte envelope and writes the checkpoint. Replay uses a 271,749,328-byte request with the candidate layers attached.
- **Tape.** The [Boros CLI](../../examples/classify/src/model.rt) reads the CSV, shuffles indices, differentiates each batch on a fresh tape and saves the checkpoint in one process. Its internal stages share one timer.
- **PyTorch.** The host uses NumPy for CSV loading and normalization and arranges one epoch of tensors at a time. Both eager Python loops use `addmm` for linear layers. The explicit loop uses ATen’s `threshold_backward` for the ReLU derivative, computes the hidden gradient with the old weights and updates in place. The autograd loop calls `torch.autograd.grad` once per batch. Both save the same checkpoint format.

The **Updates or executable** column measures the complete FIT1 executable or the PyTorch update loops. Only the **total** column spans the same input and output boundary. Individual stage medians need not add up to the median total.

## Controls and checks

- **Environment.** Intel Core i5-14400, logical CPU 0, Linux x86-64. Each round uses a fresh worker pinned before loading numerical libraries. Six thread variables, PyTorch intra-op and inter-op settings and the inspected OpenBLAS and OpenMP pools all specify one thread. Python 3.14.5, NumPy 2.5.0, CPU PyTorch 2.16.0 and threadpoolctl 3.8.0.
- **Timing.** One full warm-up is recorded separately. Each of the five paths runs in every position four times. Each ordered pair appears consecutively four times within rounds. We keep all samples. Timers include native process startup and ordinary file writes without `fsync`. Compilation, proof construction, downloads, Python imports and thread setup (690.240 ms median), output checks and held-out evaluation are outside the timers.
- **Inputs.** The runner reconstructs a FIT1 byte stream from the actual PyTorch tensors and rates outside the timer. Its SHA-256 must match the pinned training request. Every timed FIT1 and SEQ1 request is checked for size and digest.
- **Outputs.** Every run must reproduce its own warm-up checkpoint exactly. Both Boros paths also match every byte of the published model. Independent scalar evaluation compares all 4,810 parameters and all 17,970 held-out scores per PyTorch checkpoint against the Boros reference. The largest absolute errors were 1.44 × 10⁻¹⁵ and 1.55 × 10⁻¹⁵ respectively. The Boros CLI and native PyTorch predictions must also match every scalar top choice.
- **Proof scope.** The trainer and verifier use `o3 = True` and `fallback = False` with [pinned verdicts](../../examples/sequential_fit/README.md). Their proofs cover the calculations on the supplied bytes. The Python recipe, checkpoint envelope, data provenance, timing, accuracy and experimental tape remain outside those proofs.

## Reproduce

Audit the checked-in result offline using Python 3.11 or later. The validator checks source hashes, verdict pins, timing arithmetic, schedule balance, the confusion matrix and exact error frequencies, then rejects eleven altered records. The stored record cannot authenticate the original machine.

```sh
python3 -B benchmark/digits/validate.py
```

For fresh timings, use the [pinned toolchain](../../README.md#run-the-proof) on x86-64 Linux. From the Boros root, [build the trainer and verifier](../../examples/sequential_fit/README.md#start-with-three-layers) and keep `trainer` and `verifier` set in your shell. Wheel availability depends on your Python version.

```sh
run=$(mktemp -d)
python3 -m venv "$run/env"
. "$run/env/bin/activate"
python -m pip install numpy==2.5.0 threadpoolctl==3.8.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
BOROS_STRICT_TOOLCHAIN=1 python3 -B examples/classify/demo.py "$RATTLE" "$run/demo"
python3 -B benchmark/digits/run.py "$run/demo" "$trainer" "$verifier" "$run/timings"
python3 -B benchmark/digits/validate.py "$run/timings/results.json" \
  --demo "$run/demo" --binaries "$trainer" "$verifier"
```

The runner keeps four checkpoints and a measurement file in a new directory. It defaults to the first available CPU and 20 rounds. Use `--cpu N` and `--rounds N` to choose a CPU and a positive multiple of ten rounds. Pass `--lock FILE` to coordinate with other users via `flock` once per round. The validator's `--demo` option recomputes numerical comparisons from the saved checkpoints and original test data. Use `--models DIRECTORY` when the checkpoints live elsewhere.

E. Alpaydin and C. Kaynak (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark uses the original train and test splits. The record contains aggregate evaluation results and no source images.
