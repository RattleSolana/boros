# One epoch of MNIST training

How long does it take to update all 101,770 parameters of a real digit classifier? Each method sees the same 60,000 images, initial parameters, class labels, row permutation and 469 minibatches. The model is 784 → 128 → 10 with ReLU, mean cross-entropy and plain SGD at 0.1. Each batch has 128 rows except the last 96. All methods use binary64 on a single logical CPU of an Intel Core i5-14400.

## Computing weight gradients directly

[Prepared run A](transpose.json) · [Run B](transpose_b.json) · [Run C](transpose_c.json) · [Fresh inputs](transpose_fresh.json) · [Boros 0.2.0a19](https://github.com/RattleSolana/boros/tree/009f2fc) · [Audit](audit.py)

| Method | Prepared dataset, 30 rounds | Fresh Boros data, 10 rounds |
| --- | ---: | ---: |
| Boros Python `fit` | **342.013 ms** | **392.412 ms** |
| PyTorch autograd | 577.381 ms | 577.410 ms |
| PyTorch, explicit gradient | 519.216 ms | 518.173 ms |
| Candle autograd | 1,279.257 ms | 1,277.864 ms |
| Boros, prepared request | 337.233 ms | 342.242 ms |

With a prepared dataset, the Boros call delivered **1.69× PyTorch autograd throughput**, **1.52× explicit PyTorch** and **3.74× Candle**. It cleared the 1.5× target against each method in all 30 paired rounds. The margin against explicit PyTorch is narrow. Its time divided by Boros time ranged from 1.509 to 1.527. With data preparation included, the medians give 1.47×, 1.32× and 3.26× respectively.

The prepared column pools three separate invocations of ten balanced rounds on the same machine. Their individual Boros medians were 342.064, 341.769 and 342.060 ms. The fresh column comes from one invocation. Both comparisons use resident PyTorch and Candle data. Final parameters matched within 5.56 × 10⁻¹⁶ and every method reproduced its own earlier output digest. The prebuilt request is a diagnostic excluded from the ratios.

The [checked kernel](../../rattle/linalg/src/left.rt) can read a column of a sparse input directly when computing XᵀG. This avoids allocating the full transpose. Each dot still visits source rows in order. The previous prepared median was 353.930 ms. Fully dense inputs can reverse the ranking, as the [density sweep](../density/README.md) on the preceding runtime shows.

## Verified products and less copying

[Prepared run](stream.json) · [Fresh run](stream_fresh.json) · [Boros 0.2.0a17](https://github.com/RattleSolana/boros/tree/7a86a38) · [Audit](audit.py)

| Method | Prepared dataset | Fresh Boros data |
| --- | ---: | ---: |
| Boros Python `fit` | **353.930 ms** | **400.479 ms** |
| PyTorch autograd | 576.482 ms | 576.503 ms |
| PyTorch, explicit gradient | 517.737 ms | 517.868 ms |
| Candle autograd | 1,278.520 ms | 1,278.350 ms |
| Boros, prepared request | 349.640 ms | 355.597 ms |

With the data prepared, the public Boros call delivered **1.63× PyTorch autograd throughput**, **1.46× explicit PyTorch** and **3.61× Candle**. It cleared the 1.5× target in all ten rounds against autograd and Candle and in zero rounds against the explicit PyTorch implementation. With fresh data the ratios were 1.44×, 1.29× and 3.19× respectively. All 101,770 parameters agreed within 5.56 × 10⁻¹⁶. These numbers measure one single-threaded, binary64 workload with sparse image inputs. They do not predict performance on dense data, GPUs or arbitrary models.

Each column is a separate set of ten balanced rounds. The other frameworks start with resident data in both experiments. In the prepared column Boros begins with the validated dataset from `net.prepare(images, labels)`. In the fresh column the timer includes that input work. Both Python calls shuffle, encode the schedule, launch the checked program and move the resulting model back. The final row times an already assembled request as a diagnostic. It omits more work and is excluded from the throughput claims.

### Where the time went

| Boros version | Prepared dataset | Fresh data |
| --- | ---: | ---: |
| [0.2.0a16](https://github.com/RattleSolana/boros/tree/23393d7) · [prepared](tiled.json) · [fresh](tiled_fresh.json) | 392.826 ms | 460.532 ms |
| [0.2.0a17](https://github.com/RattleSolana/boros/tree/7a86a38) · [prepared](stream.json) · [fresh](stream_fresh.json) | 353.930 ms | 400.479 ms |

The first revision includes [tiled products](../../rattle/linalg/proofs/Tiled.antt) and [sparse rows](../../rattle/linalg/proofs/Sparse.antt) that share an ordered traversal across two blocks of 16 columns. The second uses the **same checked executable**. It sends sections of the request directly to an anonymous file, creates image row views on demand and interleaves uncached rows in small blocks. The prepared median fell by 9.9% and the fresh median by 13.0%. These four runs used logical CPU 2. The earlier results below used a different logical CPU and build of the same locked Candle sources. The audit requires identical input bytes and per-method output digests across all seven experiments.

## Earlier compact rows and reusable datasets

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
- Boros uses the proof-checked Rattle trainer and an explicit gradient. The default call starts from compact uint8 images and labels. The timer includes validating and hashing data, generating the shuffle, encoding and sending the request, starting the process, decoding images, training and returning the new model. The prepared-request diagnostic starts with the request bytes ready. It still includes process startup, transport, decoding and returning the state.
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

Use a new output path. Repeat with `--reuse` for a prepared dataset. The [current Python driver](measure.py) records the transfer implementation. Use `--cpu 2` to select the same logical CPU as the two latest revisions. `python3 -B benchmark/mnist/audit.py` checks the published manifest, timing order, samples, measurement source and negative controls with the standard library. A record audit can detect changes to the published numbers. Reproduce the run to measure a different machine.
