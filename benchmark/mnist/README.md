# One epoch of MNIST training

How long does it take to update all 101,770 parameters of a real digit classifier? Each method sees the same 60,000 images, initial parameters, class labels, row permutation and 469 minibatches. The model is 784 → 128 → 10 with ReLU, mean cross-entropy and plain SGD at 0.1. Each batch has 128 rows except the last 96. All methods use binary64 on a single logical CPU of an Intel Core i5-14400.

## Compact rows and reusable datasets

[Prepared dataset run](prepared.json) · [Fresh dataset run](compact.json) · [First wide trainer](baseline.json) · [Audit](audit.py)

| Method | Prepared dataset | Fresh Boros data |
| --- | ---: | ---: |
| Boros Python `fit` | **515.738 ms** | **592.723 ms** |
| PyTorch autograd | 578.019 ms | 579.881 ms |
| PyTorch, explicit gradient | 518.968 ms | 520.307 ms |
| Candle autograd | 1,277.812 ms | 1,278.487 ms |
| Boros, prepared request | 500.354 ms | 501.740 ms |

Each column is a separate ten-round experiment. The PyTorch and Candle methods always start with their datasets in memory. In the first column, Boros also starts from validated, reusable data created by `model.prepare(images, labels)`. Its `fit(data)` call still shuffles, starts a process, sends a request, converts pixels and performs the updates. The second column includes Boros dataset preparation on every call.

With prepared data Boros delivered **1.12× PyTorch autograd** throughput and **2.48× Candle** throughput, ahead in all ten rounds against both. Explicit PyTorch and Boros differed by less than 1% in median time. The 1.5× throughput target was met against Candle in every round and against neither PyTorch method. With fresh data, Boros trailed PyTorch autograd by 2.2% in throughput.

The [checked sparse kernel](../../rattle/linalg/proofs/Sparse.antt) reuses the nonzero coefficients of a left-hand row across adjacent columns. The [batch reader](../../examples/dense_net/README.md) keeps pixels as bytes until an update needs them. Both changes benefit MNIST, where many pixels are zero. The full public call with fresh data fell from 1,284.104 ms to 592.723 ms, a **2.17×** throughput improvement. All three experiments have identical input packet and per-method output digests. The result is specific to this hardware, precision, sparsity and workload.

## First wide trainer

[Raw samples](baseline.json) · [Boros source at measurement](https://github.com/RattleSolana/boros/tree/6436dd6) · [Original Python driver](https://github.com/RattleSolana/boros/blob/7dd8012/benchmark/mnist/measure.py) · [Candle driver](candle/src/main.rs)

| Method | Median time | Images/s |
| --- | ---: | ---: |
| PyTorch, explicit gradient | 517.155 ms | 116,019 |
| PyTorch autograd | 576.800 ms | 104,022 |
| Boros, prepared request | 1,156.567 ms | 51,878 |
| Candle autograd | 1,274.263 ms | 47,086 |
| Boros Python `fit` | 1,284.104 ms | 46,725 |

Boros delivered 0.449× the throughput of PyTorch autograd and 0.992× that of Candle. Its public API won two of ten rounds against Candle and none against PyTorch. All methods finished within 5.56 × 10⁻¹⁶ of the Boros parameters in maximum absolute error. Both Boros paths produced identical bytes.

## What the stopwatch includes

- PyTorch 2.16.0+cpu with MKL, and Candle 0.11.1 built in release mode for the local CPU, start with resident tensors, precomputed batch indices, a fresh model and an initialized optimizer. The timer includes gathering each batch, forward and backward passes and updates. Parameter extraction and the Candle process protocol are outside the timer.
- The explicit PyTorch control computes the gradient of cross-entropy from the softmax and uses in-place matrix updates. The autograd methods also compute the scalar loss.
- Boros uses the proof-checked Rattle trainer and an explicit gradient. The default call starts from compact uint8 images and labels. The timer includes validating and hashing data, generating the shuffle, encoding and sending the request, starting the process, decoding images, training and returning the new model. The prepared path starts with the request bytes ready. It still includes process startup, transport, decoding and returning the state.
- All methods exclude imports, disk loading, initialization, accuracy evaluation and replay. This measures training latency. The [12-epoch accuracy and replay experiment](../../examples/mnist/README.md) uses a different learning rate and momentum.

Each method warms up once. NumPy checks every trained parameter against Boros with absolute tolerance 10⁻¹⁰ and relative tolerance 10⁻⁸. Every timed output must repeat its own warm-up SHA-256. Ten rounds balance method position and preceding method. Throughput ratios use medians. A 1.5× win requires at most two thirds of the other method's time.

## Reproduce

Use the [x86-64 Linux runtime](../../README.md), a current Rust toolchain, NumPy and CPU PyTorch. Run from the repository root. Choose an available CPU with `--cpu` if core 0 is unavailable. The dataset helper downloads the public training set once and checks its pinned digests.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR="$PWD/target/mnist"
cargo build --release --locked --jobs 2 --manifest-path benchmark/mnist/candle/Cargo.toml
python3 -B -c 'from boros.datasets import mnist; mnist("data/mnist", download=True)'
python3 -B benchmark/mnist/measure.py --data data/mnist \
    --candle "$CARGO_TARGET_DIR/release/boros-mnist-candle" --out /tmp/mnist-timing.json
```

Use a new output path. Repeat with `--reuse` for a prepared dataset. The [current Python driver](measure.py) adds that option. `python3 -B benchmark/mnist/audit.py` checks the published manifest, timing order, samples, measurement source and negative controls with the standard library. A record audit can detect changes to the published numbers. Reproduce the run to measure a different machine.
