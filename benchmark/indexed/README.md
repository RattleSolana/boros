# Training from an indexed dataset

The 120-epoch Optdigits run needs **3,291,248 bytes** of training input with IDX1, down **98.79%** from FIT1’s 271,710,828 bytes. The proof-enabled Rattle trainers produced identical bytes for every trained parameter. Median time from CSV to a saved model fell from **887.533 ms to 605.150 ms**, a **31.82% reduction**.

[Raw measurements](results.json) · [Audit](audit.py) · [Request encoder and expansion check](packet.py) · [Rattle trainer](../../examples/indexed_fit/src/main.rt) · [Original comparison](../digits/README.md)

## What changes on the wire

Both programs train a 64 → ReLU(64) → 10 classifier for 7,200 mini-batches. FIT1 transmits features and one-hot targets with every update. IDX1 sends each of the 3,823 examples once, then sends an ordered list of 16-bit row indices with each batch size and learning rate. The [general IDX1 encoder](../../examples/indexed_fit/README.md#build-a-request-from-python) also supports repeated indices and arbitrary batch order.

| Input in bytes | FIT1 | IDX1 |
| --- | ---: | ---: |
| Header | 8 | 12 |
| Initial layers | 38,500 | 38,500 |
| Binary64 features and targets | 271,585,920 | 2,263,216 |
| Update headers | 86,400 | 72,000 |
| Row indices | 0 | 917,520 |
| **Total** | **271,710,828** | **3,291,248** |

The FIT1 request is 82.56 times the size of the IDX1 request. This ratio describes bytes on stdin. Both programs still compute every update. The timing run used local files and measured no network transfers.

## From CSV to a saved model

Median milliseconds across 20 measured rounds on one Intel Core i5-14400 thread. Smaller values are faster. The interval spans the first and third inclusive quartiles.

| Training path | Total | Middle 50% | Host preparation | Updates or executable | Save |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boros IDX1, proof-enabled | 605.150 | 604.688–608.027 | 111.834 | 493.558 | 0.097 |
| Boros FIT1, proof-enabled | 887.533 | 875.631–892.781 | 221.004 | 664.639 | 0.118 |
| Boros tape, `--unproved` | 542.525 | 541.517–543.524 | included | entire CLI | included |
| PyTorch explicit gradients | 482.694 | 478.112–502.273 | 159.387 | 321.347 | 0.137 |
| PyTorch autograd | 857.456 | 838.301–860.809 | 180.176 | 675.934 | 0.144 |

IDX1 finished ahead of FIT1 and PyTorch autograd in all 20 rounds. The ratio of median times gave IDX1 **1.47× the throughput of FIT1** and **1.42× that of PyTorch autograd**. It reached the 1.5× throughput target against FIT1 in three rounds and against PyTorch autograd in none. The experimental Boros tape and PyTorch with explicit gradients both finished ahead of IDX1 in every round.

The two Rattle trainer times include starting the executable, reading and decoding the packet, performing the updates and returning all trained layers. The benchmark’s Python encoder prepares a fresh temporary file for each fit and adds the 12-byte `BOROSDG1` header when saving. The experimental tape reads the training CSV and writes the model in one native process. The PyTorch update column covers only the update loops. The **total** column compares the same CSV and output checkpoint boundary. Stage medians need not add up to the median total.

## Checks and scope

- **Same work.** The [Optdigits recipe](../../examples/sequential_fit/digits.py) fixes all starting weights, shuffles each epoch independently, scales pixels by 1/16 and uses SGD on summed squared error with rate 0.0625 divided by the actual batch size. Each epoch uses 59 batches of 64 images and one batch of 47.
- **Same inputs.** The auditor reconstructs the row indices and rates for every update. The runner also expands the measured IDX1 request into the entire ordered FIT1 byte sequence and checks its digest against the published reference. It encodes the actual PyTorch tensors and rates and requires the same digest. Every timed packet gets a size and digest check.
- **Same outputs.** Each timed run reproduces its own first checkpoint exactly. Both proof-enabled trainers and the experimental tape match all 38,512 bytes of the published model. The [PRD1 predictor](../../examples/sequential_fit/predict_net/src/main.rt) reproduces all 17,970 scores bit for bit against an independent scalar calculation. The native PyTorch predictions agree on all 1,797 images, with **1,732 correct (96.38%)**. Against the Boros reference, the largest PyTorch parameter error was 1.44 × 10⁻¹⁵ and the largest native PyTorch score error was 1.55 × 10⁻¹⁵.
- **Timing.** We reuse the [original FIT1, tape and PyTorch implementations](../digits/run.py) in the [same run as IDX1](compare.py). One full warm-up precedes the 20 measured rounds. Each path occupies every position four times, and each ordered pair of distinct paths occurs consecutively four times. We retain every measured round. Python imports and thread setup (695.251 ms median), downloads, compilation, proof checking, evaluation and output checks are outside the timers. File writes finish at close, without `fsync`.
- **Host.** Linux x86-64, CPU 0. The runner pins each worker before loading numerical libraries. It sets six thread variables and checks PyTorch’s intra-op and inter-op settings and the loaded OpenBLAS and OpenMP pools. The [manifest](results.json) includes source and binary hashes, library versions and runtime settings. The [indexed proof](../../examples/indexed_fit/README.md#verification-boundary) connects an accepted request to the ordered updates and the final bytes on stdout. Both Rattle trainers use O3 with optimizer fallback disabled. Training-data selection, the host encoder, timing and model quality are outside those proofs.

## Reproduce

For the published results, run the commands below at [the measured CPU alpha source](https://github.com/RattleSolana/boros/tree/a778704d59aecf12e9d5fb05aa3f27a86d90e28e). From a newer checkout, use `sh scripts/audit-benchmarks.sh` to check the original sources and records together.

From the Boros root, audit the published record offline with the Python 3.11+ standard library.

```sh
python3 -B benchmark/indexed/audit.py
```

For new measurements, follow the [pinned compiler setup](../../README.md#run-the-proof) on Linux x86-64 with AVX2. We used Python 3.14.5. Wheel availability depends on your Python version.

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/indexed_fit \
  //examples/sequential_fit/train_net //examples/sequential_fit/predict_net
indexed=bazel-bin/examples/indexed_fit/indexed_fit
trainer=bazel-bin/examples/sequential_fit/train_net/train_net
predictor=bazel-bin/examples/sequential_fit/predict_net/predict_net
for binary in "$indexed" "$trainer" "$predictor"
do
  cmp "$binary" "$binary.verdict" || exit 1
  test ! -e "$binary.verdict.axioms" || exit 1
done

run=$(mktemp -d)
python3 -m venv "$run/env"
. "$run/env/bin/activate"
python -m pip install numpy==2.5.0 threadpoolctl==3.8.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
BOROS_STRICT_TOOLCHAIN=1 python3 -B examples/classify/demo.py "$RATTLE" "$run/demo"
python3 -B benchmark/indexed/compare.py "$run/demo" "$indexed" "$trainer" "$predictor" "$run/times"
python3 -B benchmark/indexed/audit.py "$run/times/results.json" --demo "$run/demo" \
  --binaries "$indexed" "$trainer" "$predictor"
```

The runner checks the three executable pins, then writes the raw record and five checkpoints in a new directory. Pass `--cpu N` to select a different allowed CPU, `--rounds N` for any positive multiple of ten, or `--lock FILE` to coordinate one round at a time with other jobs. With `--demo`, the auditor rebuilds the packet, checks that swapping two row indices changes the expanded request, and re-evaluates the retained checkpoints. The record alone cannot authenticate the original machine.

E. Alpaydin and C. Kaynak (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The benchmark uses the original training and test splits. The record contains aggregated error frequencies and no images.
