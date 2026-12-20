# Sharing a verified shuffle with PyTorch

On Optdigits, the Boros SDK trained and saved a model in **551.252 ms** at the median. PyTorch autograd took **709.450 ms** with the same Rattle shuffle, giving Boros **1.29× the throughput**. PyTorch with explicit gradients was fastest at **356.912 ms**. All eight paths agreed on every test prediction, with **1,732 of 1,797 correct** (96.38%).

[Raw rounds](results.json) · [Audit](audit.py) · [Runner](measure.py) · [Shuffle specification](../../examples/permutation/epoch_order/specs/Lib.antt) · [Indexed training](../indexed/README.md)

## What changed

A 12-byte `PRM1` request specifies 3,823 rows, 120 epochs and seed 1709. The [Rattle program](../../examples/permutation/src/main.rt) returns 458,760 little-endian 16-bit indices in one call. Its [success condition](../../examples/permutation/specs/Lib.antt) ties the output to the exact sequence of swaps and requires every epoch to contain each row once.

Each accelerated fit calls this program afresh inside its timer. Boros packs the indices into an `IDX1` training request. PyTorch converts them to 64-bit indices for `index_select` and uses the [original update loops](../digits/run.py). Switching to PRM1 preserved every checkpoint byte for Boros and for each PyTorch method.

## From CSV to a closed checkpoint file

These are median milliseconds and inclusive quartiles across 24 rounds on one Intel Core i5-14400 logical CPU. Lower is faster.

| Training path | Row order | Median | Middle 50% |
| --- | --- | ---: | ---: |
| Boros SDK, indexed | PRM1 | 551.252 | 550.593–551.841 |
| PyTorch autograd | PRM1 | 709.450 | 706.524–734.505 |
| PyTorch explicit gradients | PRM1 | 356.912 | 355.107–358.590 |
| Boros direct IDX1 | Python | 605.089 | 604.655–606.118 |
| PyTorch autograd | Python | 831.328 | 828.098–842.720 |
| PyTorch explicit gradients | Python | 475.937 | 473.945–477.640 |
| Boros expanded FIT1 | Python | 865.999 | 864.400–867.896 |
| Boros experimental tape, `--unproved` | Native | 541.296 | 541.029–541.590 |

PRM1 reduced PyTorch autograd's median time by **14.66%** and explicit gradients by **25.01%**. Boros SDK took **8.90%** less time than direct IDX1. That comparison also changes the Python encoder and how it passes the packet to the trainer. The SDK and direct IDX1 sent identical bytes to the same executable.

With PRM1 on both sides, the SDK finished ahead of PyTorch autograd in 24 of 24 paired rounds and fell short of the 1.5× target in every round. Against autograd with Python shuffling, the ratio of medians was 1.508× and 18 of 24 rounds reached 1.5×. With the same PRM1 shuffle, PyTorch explicit gradients beat the SDK in 24 of 24 rounds.

These timings use the SDK with [signed submission support](../../docs/submissions.md). This benchmark times ordinary training and saving. Signing and independent replay are separate operations. The [previous measurement](https://github.com/RattleSolana/boros/blob/c03de3bdc2d60439fe275699e0de65b2e5ecdcb6/benchmark/permutation/README.md) used the earlier SDK. All eight checkpoint digests and the complete evaluation record are unchanged.

## What the checks establish

- The [recipe](../../examples/sequential_fit/digits.py) fixes a binary64 64 → ReLU(64) → 10 network, initial weights, pixel scaling, shuffled rows and 7,200 SGD updates. The runner hashes both PyTorch batch streams and expands IDX1 to check the same FIT1 inputs and learning rates.
- Every fit matches its own warm-up checkpoint byte for byte. All four Boros paths match the same 38,512-byte file. The Rattle predictor matches an independent scalar calculation on all 17,970 scores. The largest absolute difference between PyTorch and Boros scores was below 1.56 × 10⁻¹⁵.
- Each method ran once per round after one full warm-up. Each occupied every position three times, and each ordered pair appeared consecutively three times. The runner pins a fresh process per round to CPU 0 and checks for single-threaded numerical libraries. The timers include CSV loading, initialization, shuffling, training and saving without `fsync`. Imports, thread setup, builds, proofs, evaluation and benchmark audits run outside the timers.
- The [trainer proof](../../examples/indexed_fit/README.md#verification-boundary) covers the ordered updates in the supplied packet. Dataset selection, Python packing, execution on the reported host, timing and accuracy remain outside the proofs. These results describe one model and CPU.

## Reproduce

For the published results, run the commands below at [the measured CPU alpha source](https://github.com/RattleSolana/boros/tree/a778704d59aecf12e9d5fb05aa3f27a86d90e28e). From a newer checkout, use `sh scripts/audit-benchmarks.sh` to check the original sources and records together.

From the project root, check the recorded source hashes, schedule, output digests and timing arithmetic with Python 3.11+ and its standard library. The auditor also tests 15 altered records.

```sh
python3 -B benchmark/permutation/audit.py
```

For a fresh measurement, follow the [pinned compiler setup](../../README.md#run-the-proof) on Linux x86-64 with AVX2. The measured run used Python 3.14.5 and the following CPU wheels.

```sh
set -eu
run=$(mktemp -d)
mkdir "$run/bin"
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/permutation //examples/indexed_fit \
  //examples/sequential_fit/train_net //examples/sequential_fit/predict_net
for target in permutation indexed_fit sequential_fit/train_net sequential_fit/predict_net
do
  binary="bazel-bin/examples/$target/${target##*/}"
  cmp "$binary" "$binary.verdict"
  test ! -e "$binary.verdict.axioms"
  cp "$binary" "$run/bin/"
done
python3 -m venv "$run/env"
. "$run/env/bin/activate"
python -m pip install numpy==2.5.0 threadpoolctl==3.8.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
BOROS_STRICT_TOOLCHAIN=1 python -B examples/classify/demo.py "$RATTLE" "$run/demo"
python -B benchmark/permutation/measure.py "$run/demo" "$run/bin" "$run/times"
lib=$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')
python -B benchmark/permutation/audit.py "$run/times/results.json" \
  --demo "$run/demo" --binaries "$run/bin" --libraries "$lib"
```

The runner saves all eight checkpoints beside the raw record. Select an allowed CPU with `--cpu N`, choose a positive multiple of eight with `--rounds N`, or coordinate each round with `--lock FILE`. The full audit rechecks the checkpoint files, reconstructs every batch, rejects a swapped pair of indices and recomputes the scalar scores.

E. Alpaydin and C. Kaynak (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark uses the original splits. The public record contains aggregate errors and digests.
