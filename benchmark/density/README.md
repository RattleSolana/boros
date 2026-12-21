# Dense training across input densities

How much does the comparison depend on zeros in the input? The primary case uses **100% nonzero features**. Two related cases retain about half and one tenth of the same entries. Both controls reuse the exact amplitude of every retained feature. The activation and gradient distributions can change with the inputs, so a difference in time cannot be attributed to one kernel alone.

Each method trains a 784 → 128 → 10 ReLU classifier for one epoch of mean cross-entropy and plain SGD at 0.1, in binary64. The 60,000 rows yield 468 full minibatches of 128 and one of 96. All 101,770 parameters, including biases, start at the same values and are compared in the same order. The [MNIST drivers](../mnist/measure.py) and [Candle worker](../mnist/candle/src/main.rs) supply the training paths. The synthetic data requires no downloads. Random labels make this a training cost measurement with no accuracy interpretation.

## What changed with density

[Raw timings and outputs](results.json) · [Measurement code](measure.py) · [Training source](https://github.com/RattleSolana/boros/tree/e30c955) · [Audit](audit.py)

Each entry is the median time per epoch in milliseconds. The comparison uses one logical CPU on an Intel Core i5-14400, Boros 0.2.0a17, PyTorch 2.16.0+cpu with MKL and Candle 0.11.1.

| Nonzero features | Boros fit | PyTorch autograd | PyTorch explicit | Candle autograd | Prebuilt Boros request |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 712.766 | 574.993 | **510.188** | 1,277.278 | 708.034 |
| ~50% | 645.487 | 574.379 | **520.565** | 1,277.678 | 640.209 |
| ~10% | **278.017** | 575.127 | 529.990 | 1,277.232 | 273.217 |

**PyTorch won the dense cases.** With every feature nonzero, PyTorch autograd delivered 1.24× the throughput of Boros and the explicit gradient delivered 1.40×. At about 10% nonzero, Boros delivered **2.07×** the throughput of PyTorch autograd, **1.91×** explicit PyTorch and **4.59×** Candle. It cleared 1.5× against both PyTorch paths in all ten rounds at that density and in none of the other twenty. It cleared 1.5× against Candle in all thirty.

Boros can skip exact zeros while preserving the order of the remaining products. This helps explain why [MNIST](../mnist/README.md) favors Boros. These three measurements do not locate a universal crossover. All final parameters agreed within 2.23 × 10⁻¹⁶ of Boros. Both Boros paths returned identical bytes.

## Data and timing

The [generator](workload.py) uses independent seeded streams for nonzero unsigned bytes, mask ranks and class labels. Rejection sampling gives amplitudes from 1 to 255 and ranks from 0 to 249. The 50% case retains ranks below 125 and the 10% case retains ranks below 25. Each report includes exact nonzero counts and SHA-256 digests for images, labels, permutation and initial parameters. Every class occurs 6,000 times. All methods divide input bytes by 255 and share model seed 12345 and shuffle seed 1709.

Each density runs in a fresh Python process on the requested logical CPU. Preparation, imports and initialization are outside the timers. Each method starts from the initial parameters for every epoch.

| Method | Timed operations |
| --- | --- |
| `boros` | Public `fit` on prepared byte rows, including shuffle, encoding, process startup, transfer, pixel conversion, updates and returned model |
| `boros_packet` | Diagnostic using a prebuilt request, including process startup, transfer, pixel conversion, updates and returned state |
| `torch` | Resident PyTorch tensors, batch gathering, forward pass, scalar loss, autograd and optimizer step |
| `torch_explicit` | Resident PyTorch tensors, batch gathering, forward pass, explicit softmax gradient and in-place parameter updates |
| `candle` | Resident Candle tensors, batch gathering, forward pass, scalar loss, autograd and SGD inside the Rust worker |

PyTorch and Candle use precomputed batch indices and extract final parameters after stopping their timers. The explicit gradient methods skip computing the scalar loss. Compare the public Boros API with each competitor separately. The packet path isolates some host costs. The reported ratios divide the competitor's median time by the API's median time for the same data.

One warm-up per method checks all final parameters for finiteness and maximum absolute error below 10⁻¹⁰ against Boros. The two Boros outputs must match byte for byte. Ten measured rounds balance method position and immediate predecessor within each case. Every timed output must reproduce its own warm-up digest. Densities always run in the order 100%, 50%, 10%. System changes between cases can affect their relative times.

## Reproduce

Use x86-64 Linux with the Boros CPU runtime, Python 3.11 or later, NumPy, CPU PyTorch and the release Candle worker. From the repository root, choose an available logical CPU and a new output path. Reuse an existing matching worker or build it with the locked manifest.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1 CANDLE_NUM_THREADS=1 CANDLE_CPU_AFFINITY=0
export RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR="$PWD/target/mnist"
cargo build --release --locked --jobs 2 --manifest-path benchmark/mnist/candle/Cargo.toml
python3 -B benchmark/density/measure.py --cpu 0 \
    --candle "$CARGO_TARGET_DIR/release/boros-mnist-candle" --out density.json
python3 -B -S benchmark/density/audit.py density.json
```

The [audit](audit.py) uses the Python standard library and local Boros sources. It regenerates the fixtures, checks source hashes, job details, thread settings, output consistency and timing order, then recalculates medians. Pass `--sha256` with the separately retained digest printed by the run to detect edits to any sample or metadata. The audit cannot independently attest the original machine, binaries or measured times. Rerun the benchmark to check those on your own system.
