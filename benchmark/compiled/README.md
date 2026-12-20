# Linear training with a compiled PyTorch loop

How much of the training gap remains when every update runs in C++? On one Intel Core i5-14400 thread, **Boros finished 20 updates in 15.15 µs** at 32 rows × 16 inputs × 8 outputs. The fastest alternative here used PyTorch's [ATen tensor library](https://docs.pytorch.org/cppdocs/api/aten/index.html) from C++ with reusable buffers. It took **53.16 µs**, giving Boros **3.51× the throughput** for that fit. For the largest matrix product, C++ ATen finished first.

[Raw samples and manifests](results.json) · [Audit](../../check/compiled.py) · [Rattle](../src/main.rt) · [Candle](../candle/src/main.rs) · [C++](aten.cpp) · [Python](run.py) · [Main CPU comparison](../README.md)

## Training

Median microseconds per complete fit across 24 rounds. Smaller values are faster. Shapes are rows × inputs × outputs. Each fit includes parameter initialization and 20 full-batch SGD updates on summed squared error at rate 0.001. The smaller case starts with nonzero weights and bias. The larger one starts at zero.

| Gradients and shape | Boros | Candle | C++ ATen | C++ reuse | Python | Python reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Explicit, 4 × 3 × 2 | 2.98 | 41.56 | 168.35 | 46.89 | 308.48 | 119.59 |
| Explicit, 32 × 16 × 8 | 15.15 | 66.18 | 179.13 | 53.16 | 309.96 | 121.92 |
| Reverse mode, 4 × 3 × 2 | 11.22 | 139.26 | 539.18 | — | 896.29 | — |
| Reverse mode, 32 × 16 × 8 | 45.12 | 191.54 | 557.63 | — | 899.54 | — |

- **Explicit gradients.** Boros calls `Linear::try_fit`. The plain C++ and [Python](../compare.py) loops evaluate the residual `X @ W + b - Y` and apply the weight and bias gradients with separate tensor operations. Candle implements the same updates in Rust.
- **Reuse.** Both PyTorch variants here use inference mode for manual gradients, transpose once per fit and allocate residual and bias-gradient buffers once per fit. They use `addmm` for prediction and `addmm_` for the weight update. Folding the learning rate into this update can change rounding.
- **Reverse mode.** Each framework differentiates the scalar loss anew on each step. The C++ loop calls `torch::autograd::grad`. The manual reuse paths have no backward pass.

Moving the larger plain PyTorch loop into C++ cut its median from 309.96 to 179.13 µs. Changing the C++ tensor operations and reusing storage cut it further to 53.16 µs. These differences include object construction, API choices and dispatch. They cannot isolate the cost of crossing the Python boundary or establish a speedup for arithmetic alone. Both PyTorch interfaces use eager execution from the same CPU wheel. The benchmark does not use `torch.compile`.

## Matrix products

Median microseconds per `[m,k] @ [k,n]` including output allocation. Boros uses `Tensor::try_matmul_wide` and validates both inputs and the output. The raw record also includes Boros scalar and kernel timings.

| m × k × n | Boros checked SIMD | Candle | C++ ATen | Python PyTorch |
| --- | ---: | ---: | ---: | ---: |
| 13 × 17 × 11 | 0.35 | 0.54 | 0.69 | 1.36 |
| 32 × 32 × 32 | 2.06 | 1.52 | 1.67 | 2.35 |
| 64 × 64 × 64 | 15.21 | 10.01 | 9.12 | 9.80 |

For equal work, 50% higher throughput means the peer's elapsed time divided by Boros time reaches 1.5. Boros reached that threshold against every measured peer in all 24 paired rounds for both fits, both reverse-mode runs and the rectangular product. It missed the target in all 24 rounds for both square products. The headline ratio uses unrounded medians.

## Controls and evidence

- **Scope.** Linux x86-64, logical CPU 0, binary64. Affinity and six thread variables are set before loading numerical libraries. Python checks the loaded OpenBLAS and OpenMP thread pools. Both PyTorch interfaces set and check one intra-op and one inter-op thread. The Rattle benchmark uses `-O3 --unproved`. The [proofs](../../docs/verification.md) do not cover these timings. This is a small CPU workload on one host.
- **Builds.** We reused the [main benchmark](../README.md) Boros and Candle executables after checking their manifests. Candle Core 0.11.1 used a locked release build with Rust 1.102.0 nightly. GCC 16.1.1 compiled the standalone C++20 loop with `-O3 -ffp-contract=off -fno-fast-math -DNDEBUG`. Those flags apply to the driver. PyTorch 2.16.0+cpu supplied prebuilt libraries. No Python runs in the C++ process.
- **Sampling.** Each target appears in every position four times, twice in each workload direction. Each ordered pair of distinct targets occurs consecutively four times inside rounds. Each workload gets ten warmups. Starting at 20 fits or 100, 40 or 10 products by size, we double calls until the first block reaches 50 ms. We retain elapsed nanoseconds and calls for each of 984 accepted blocks. Startup, input and target creation, printing and comparisons are outside the timer.
- **Numerics.** The harness checks every element of the last result in each accepted block against an ordered scalar reference. Boros outputs and C++ matrix products must match bit for bit on these fixtures. All other comparisons require finite results and `math.isclose` with relative tolerance 1e-10 and absolute tolerance 1e-11. Every C++ fit repeated bit for bit across rounds. The largest absolute difference from the reference over all C++ weights and biases was 1.39 × 10⁻¹⁷.
- **Audit.** The record retains all C++ fitted parameters, reference digests, source and executable hashes, three PyTorch library hashes, build settings, order and timings. The auditor independently recomputes reference arrays, checks the record, rejects eight altered records and reports medians, inclusive quartiles and paired threshold counts. The hashes alone cannot authenticate a timing run.

## Reproduce

From the repository root, audit the published record with Python 3.11 or later and no external packages.

```sh
python3 -B check/compiled.py
```

To measure again, start with the [pinned Rattle toolchain](../../README.md#run-the-proof), Cargo with Rust 2024 support and g++ with C++20 support. We used Python 3.14.5. Wheel availability depends on the Python version. The output directory must be new.

```sh
run=$(mktemp -d)
python3 -m venv "$run/env"
. "$run/env/bin/activate"
python -m pip install numpy==2.5.0 threadpoolctl==3.8.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
sh benchmark/compiled/run.sh "$RATTLE" "$run/native"
lib=$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')
python3 -B check/compiled.py "$run/native/results.json" --binaries "$run/native" --libraries "$lib"
```

[run.sh](run.sh) builds Boros, Candle and the C++ executable in sequence and measures all six paths. To reuse trusted Boros and Candle binaries from a matching build, copy `optimized`, `candle` and their two `.build.json` files into a fresh directory. Run `python3 -B benchmark/compiled/run.py DIRECTORY --cpu 0 --rounds 24` from the repository root. Choose a CPU in your affinity mask and a positive multiple of 12 rounds. Pass the resulting `DIRECTORY/results.json` to the auditor.
