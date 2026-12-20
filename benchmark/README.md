# CPU benchmarks

These measurements cover small binary64 matrices on one x86 CPU thread. Both Boros binaries use **`--unproved`**. The proofs for the [verified executables](../docs/verification.md) do not cover these timings.

For a 32-row Linear fit with explicit gradients, the optimized Boros call finished 20 updates in **24.80 µs**. The same workload took 65.80 µs in Candle. For a 64 × 64 product, the checked Boros API took 17.88 µs and PyTorch took 9.78 µs. The results depend on workload, compiler, hardware and how much work crosses a language boundary.

[Raw measurements and provenance](results.json) · [Independent audit](validate.py) · [Boros code](src/main.rt) · [Candle code](candle/src/main.rs) · [Python code](compare.py) · [C control](native.c)

## Training

Each number is the median time in **microseconds per complete 20-step run** across 18 rounds. Smaller values are faster. The dimensions are rows × input features × output features.

| Workload | Boros optimized | Candle | NumPy | PyTorch | Boros baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explicit gradients, 4 × 3 × 2 | 3.78 | 41.50 | 125.29 | 304.98 | 48.34 |
| Explicit gradients, 32 × 16 × 8 | 24.80 | 65.80 | 154.60 | 305.98 | 4097.33 |
| Reverse mode, 4 × 3 × 2 | 12.27 | 139.24 | — | 894.84 | 298.09 |
| Reverse mode, 32 × 16 × 8 | 87.92 | 190.96 | — | 900.07 | 5449.52 |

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
| Boros optimized, checked SIMD | 0.57 | 2.73 | 17.88 |
| Boros optimized, checked scalar | 1.11 | 11.75 | 90.23 |
| Candle | 0.54 | 1.53 | 10.09 |
| NumPy | 1.06 | 2.55 | 11.85 |
| PyTorch | 1.35 | 2.33 | 9.78 |
| Boros optimized, SIMD kernel | 0.37 | 1.80 | 14.30 |
| Boros optimized, scalar kernel | 0.91 | 10.84 | 86.68 |
| Native C scalar control | 0.32 | 6.12 | 48.25 |
| Boros baseline, checked SIMD | 46.36 | 406.12 | 3154.99 |
| Boros baseline, checked scalar | 13.30 | 144.43 | 1028.48 |
| Boros baseline, SIMD kernel | 44.06 | 402.15 | 3085.17 |
| Boros baseline, scalar kernel | 10.73 | 131.27 | 975.69 |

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

The validator recomputes reference values, checks source hashes against this checkout and verifies the timing arithmetic. The JSON does not authenticate the original host or establish a theorem about any timed binary.
