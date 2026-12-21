# CPU benchmarks

[Compare workloads](overview.md) · [MNIST](mnist/README.md) · [Graph autograd](graph/README.md)

These measurements cover small binary64 matrices on one x86 CPU thread. Both Boros binaries use **`--unproved`**. The proofs for the [verified executables](../docs/verification.md) do not cover these timings.

For a 32-row Linear fit with explicit gradients, the optimized Boros call finished 20 updates in **15.13 µs**. The same workload took 65.97 µs in Candle. For a 64 × 64 product, the checked Boros API took 15.20 µs and PyTorch took 9.78 µs. The results depend on workload, compiler, hardware and how much work crosses a language boundary.

[Raw measurements and provenance](results.json) · [Independent audit](validate.py) · [Boros code](src/main.rt) · [Candle code](candle/src/main.rs) · [Python code](compare.py) · [C control](native.c)

## More comparisons

- [Batched products with gradients](graph/README.md) took 0.551 ms for 256 small products in a warm session. PyTorch took 0.199 ms on the same workload.

- [MNIST on one CPU](mnist/README.md) compares the proof-enabled trainer with PyTorch and Candle across 469 updates on 60,000 images. With prepared data Boros delivered 1.69× PyTorch autograd and 3.74× Candle throughput. With fresh data it delivered 1.47× PyTorch autograd.
- [Synthetic input densities](density/README.md) vary the nonzero fraction from 100% to 10% on the same network.
- [Two-layer regression](mlp/README.md) compares 16 updates on a fixed batch.
- [CNN and Transformer training](models/README.md) compares eight changing batches with default and fused PyTorch AdamW.
- [Indexed verification](replay/README.md) checks 7,200 updates in one Rattle invocation. Its median replay time fell by 45.2% against expanded batches.
- [C++ PyTorch, Candle and Boros](compiled/README.md) measures how much of the difference remains after removing Python and preallocating buffers. The larger fit delivered 3.51× the throughput of the fastest measured alternative. Both square products missed the 1.5× throughput target.
- [One or two CPU cores](threads/README.md) compares serial and parallel Boros on a **proof-enabled** binary. Starting a thread costs more than it saves on short, narrow jobs. The 64 × 64 × 64 fit benefited from two cores in all twelve 20-step rounds.
- [End-to-end handwritten digit training](digits/README.md) compares two Boros and two PyTorch methods over 7,200 updates. The experimental Boros tape delivered 1.55× PyTorch autograd throughput. Explicit PyTorch won in all 20 rounds. The proof-enabled trainer took 869 ms, including input preparation.
- [Use the same Rattle shuffle for both frameworks](permutation/README.md) compares eight training paths on Optdigits. Median training time was 551.252 ms for the Boros SDK, 709.450 ms for PyTorch autograd and 356.912 ms for PyTorch with explicit gradients. All three used PRM1.
- [Send each row once](indexed/README.md) compares the same proof-enabled training schedule with two encodings. Indexing the rows cut the request from 271,710,828 to 3,291,248 bytes. Over 20 rounds the median fell 31.82%, from 887.533 ms to 605.150 ms.

Run `sh scripts/audit-benchmarks.sh` from a clone with history to check published records without external ML libraries. The six original benchmarks pin the exact sources they measured. The script compares their result files with [the CPU alpha snapshot](https://github.com/RattleSolana/boros/tree/a778704d59aecf12e9d5fb05aa3f27a86d90e28e) and uses its original auditors. For a shallow clone or source archive, pass the unpacked snapshot directory as the only argument.

## Training

Each number is the median time in **microseconds per complete 20-step run** across 18 rounds. Smaller values are faster. The dimensions are rows × input features × output features.

| Workload | Boros optimized | Candle | NumPy | PyTorch | Boros baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explicit gradients, 4 × 3 × 2 | 2.98 | 41.56 | 124.90 | 300.88 | 255.43 |
| Explicit gradients, 32 × 16 × 8 | 15.13 | 65.97 | 153.83 | 307.16 | 4811.30 |
| Reverse mode, 4 × 3 × 2 | 11.16 | 138.94 | — | 885.86 | 738.62 |
| Reverse mode, 32 × 16 × 8 | 45.05 | 191.16 | — | 904.16 | 11590.83 |

Each run initializes the same weights and bias and applies full-batch SGD to summed squared error at rate 0.001. Input and target creation happens before the timer. The small batch starts with nonzero parameters. The larger batch starts at zero. The independent reference gives these initial and final losses.

| Shape | Before | After |
| --- | ---: | ---: |
| 4 × 3 × 2 | 3.772461 | 2.341487 |
| 32 × 16 × 8 | 55.531250 | 42.873057 |

The explicit-gradient comparison uses `nn::Linear::try_fit` in Boros and corresponding tensor operations in the other frameworks. Boros reuses a transpose and a row of ones between updates. The reverse-mode comparison differentiates the scalar loss on every step using the Boros tape, Candle backward pass or PyTorch autograd. Plain NumPy has no reverse-mode entry in this harness. No optimizer state persists between runs.

## Matrix products

Median **microseconds per matrix multiplication**. Each row uses one implementation to compute `[m,k] @ [k,n]`. All allocate the result. The two Boros API rows validate the operands and the result on every call. The kernel rows assume validated inputs.

| Implementation | 13 × 17 × 11 | 32 × 32 × 32 | 64 × 64 × 64 |
| --- | ---: | ---: | ---: |
| Boros optimized, checked SIMD | 0.35 | 2.06 | 15.20 |
| Boros optimized, checked scalar | 0.95 | 11.06 | 87.56 |
| Candle | 0.53 | 1.54 | 10.07 |
| NumPy | 1.06 | 2.55 | 11.86 |
| PyTorch | 1.34 | 2.33 | 9.78 |
| Boros optimized, SIMD kernel | 0.30 | 1.80 | 14.26 |
| Boros optimized, scalar kernel | 0.90 | 10.78 | 86.50 |
| Native C scalar control | 0.32 | 6.13 | 48.12 |
| Boros baseline, checked SIMD | 102.23 | 532.25 | 3597.11 |
| Boros baseline, checked scalar | 33.86 | 255.25 | 1468.70 |
| Boros baseline, SIMD kernel | 77.76 | 405.83 | 3068.80 |
| Boros baseline, scalar kernel | 11.21 | 131.10 | 972.76 |

The SIMD path checks four magnitudes at once and reuses the right-hand row for two consecutive output rows at widths 4 and 8. A two-column tail handles narrow remainders. The [first CPU alpha](https://github.com/RattleSolana/boros/blob/15a870275a767373885b01a6b43b973205dbdfe9/benchmark/README.md) measured 24.80 µs for the larger explicit fit, 87.92 µs for reverse mode and 17.88 µs for the 64 × 64 checked product. The newer optimized measurements improved on all three. In baseline compiler mode, the same changes made some workloads slower, including both explicit fits.

The baseline compiler mode is particularly slow for the grouped implementation. The optimized build uses `-O3`. The C reference uses a straightforward row-major loop with contraction disabled. It is a control for native code, without a tuned BLAS backend.

## Method

- **Host.** Intel Core i5-14400, Linux 7.0.11 x86-64, glibc 2.43, logical CPU 0. Process affinity and thread environment variables are set before numerical libraries load. The record includes the inspected OpenBLAS and OpenMP pools and PyTorch intra-op and inter-op settings.
- **Tools.** Python 3.14.5, NumPy 2.5.0, CPU PyTorch 2.16.0, threadpoolctl 3.8.0, Candle Core 0.11.1 with default features disabled, Rust 1.102.0 nightly, GCC 16.1.1 with `-O3 -ffp-contract=off -std=c11` and the [pinned Rattle compiler](../RATTLE_COMPILER.sha256).
- **Timing.** Discard ten warm-ups per workload. Start with 100, 40 or 10 matrix calls by size, or 20 training runs. Double the call count and discard each shorter block until a block lasts at least 50 ms. Keep that block's elapsed nanoseconds and count. Rotate the six implementations between rounds and alternate workload order. No process startup, output conversion, printing or reference checking is timed.
- **Correctness.** Every sample's final matrix or complete final parameters are checked against an independent, ordered binary64 Python calculation. Boros must match every bit. Other implementations use `math.isclose` with relative tolerance 1e-10 and absolute tolerance 1e-11. All values must be finite, and both reference fits must reduce loss. The [executable tests](../check/matmul_differential.py) also exercise signed zero, subnormals, rounding, cancellation, extreme values and scalar tails.
- **Limits.** Candle, Boros and the C control use compiled loops. NumPy and PyTorch include Python dispatch, with the training loop in Python. Timing includes allocations and public API checks where applicable. The shapes fit the current 64-per-axis limit. This comparison says little about large models, multithreaded BLAS, GPU training, compiler verification cost or the speed of a proof-enabled executable.

## Reproduce the comparison

Start from the Boros root with the [pinned toolchain](../README.md#run-the-proof), a C compiler and Cargo with Rust 2024 edition support. Exact wheel availability depends on your Python version. The recorded build used the versions above.

```sh
run=$(mktemp -d)
python3 -m venv "$run/env"
. "$run/env/bin/activate"
python -m pip install numpy==2.5.0 threadpoolctl==3.8.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
sh benchmark/run.sh "$RATTLE" "$run/benchmark" 18
python3 -B benchmark/validate.py "$run/benchmark/results.json"
```

The output directory must be new. The script builds both Boros modes and the locked Candle target sequentially, then checks and measures all six implementations. `CARGO_TARGET_DIR` can point at an existing cache. The harness records source and executable SHA-256 digests, tools, inputs, fitted parameters, workloads, individual timings and the execution order. To inspect the stored result using only Python 3.11 or later, run `python3 -B benchmark/validate.py`.

The validator recomputes reference values, checks source hashes against this checkout and verifies the timing arithmetic. To check the measured executables as well, pass `--binaries DIR` with the original `optimized`, `baseline`, `candle` and `native_c` files. The harness normally discards the temporary C executable. Rebuild it with the recorded compiler and flags if you need a local digest comparison.

For this run we reused the previous Candle executable after checking its source and binary digests, timed it again with all other targets, and verified all four native executable hashes. The JSON does not authenticate the original host or establish a theorem about any timed binary.
