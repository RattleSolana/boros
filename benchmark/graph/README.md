# Matrix products with gradients

Measure `z = a @ b` and `z.backward(seed)` with gradients for both inputs. The times include Python graph construction, forward evaluation, both gradient products and returning the gradients. [Raw samples](session.json) · [Driver](session.py) · [Independent audit](audit.py)

## Reusing the worker

Each entry is the median of 30 single-threaded calls in milliseconds. Every plane multiplies an M × K matrix by a K × N matrix. The second row has 32 examples with eight heads each. The last three rows are single square products.

| Planes | M × K × N | Boros, isolated | Boros, warm session | PyTorch |
| ---: | --- | ---: | ---: | ---: |
| 1 | 8 × 16 × 8 | 0.540 | **0.077** | 0.089 |
| 256 | 8 × 16 × 8 | 1.741 | 0.551 | **0.199** |
| 4 | 64 × 128 × 128 | 3.373 | 1.765 | **0.661** |
| 1 | 256 × 256 × 256 | 6.533 | 4.574 | **2.176** |
| 1 | 512 × 512 × 512 | 34.061 | 29.415 | **14.682** |
| 1 | 1,024 × 1,024 × 1,024 | 217.426 | 197.253 | **109.961** |

On the smallest job, a [session](../../docs/autograd.md#reuse-a-worker) cut the median from 540 µs to 77 µs. PyTorch led on the other five shapes. At 1,024 it delivered **1.79× the throughput** of the Boros session. That gap includes data transfer to the Rattle worker and maintaining the specified order of each dot product. This experiment does not isolate their individual costs.

[0.2.0a16](https://github.com/RattleSolana/boros/tree/23393d7) used PyTorch 2.16.0+cpu with MKL, Python 3.14.5 and Linux x86-64 on logical CPU 2 of an Intel Core i5-14400. All tensors use binary64. Each method gets three untimed warm-ups. Five blocks include every order of the three methods. Input generation, gradient clearing, checking outputs and session startup are outside the timer. The isolated path starts and checks a new process per call. Both paths transfer the inputs and results. Maximum absolute error against PyTorch across the six jobs was 1.64 × 10⁻¹³ or less. The audit reconstructs all three results with scalar loops in the specified order and checks their combined digest for each shape. The largest case alone uses over three billion multiply-add pairs, so this can take a few minutes.

```sh
python3 -B benchmark/graph/audit.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -B benchmark/graph/session.py /tmp/boros-sessions.json --cpu 2
```

## Earlier batched products

[Driver](batched.py) · [All 30 rounds](results.json) · [Independent scalar audit](audit.py)

The input is a batch of 32 examples with eight independent heads each. Each head multiplies an 8 × 16 matrix by a 16 × 8 matrix. A supplied 8 × 8 cotangent drives the backward pass into both operands. This measures the two matrix operations needed by a reverse pass together with one forward product. It excludes softmax, projections and optimizer work.

| CPU implementation | Median per forward and backward | Graph nodes | Index map bytes |
| --- | ---: | ---: | ---: |
| Boros, separate products | 26.804 ms | 1,025 | 262,144 |
| Boros, batched products | 3.443 ms | 3 | 0 |
| PyTorch 2.16.0+cpu, `@` and `backward` | 0.233 ms | — | — |

Grouping products gave **7.78×** the throughput of the separate Boros graphs. PyTorch was **14.77×** as fast as the batched Boros path here. Both Boros paths use the same proof-enabled executable. The separate case reconstructs the earlier per-plane algorithm. It isolates the difference in graph construction and execution. The [MNIST benchmark](../mnist/README.md) measures a different workload with a compact training request.

The largest error against PyTorch was 1.78 × 10⁻¹⁵ for the output and 8.89 × 10⁻¹⁶ for either input gradient. All 81,920 values from both Boros paths agree byte for byte with a [scalar reference](audit.py) that accumulates each dot product in order.

### Runtime follow-up

[The next measurement](runtime.json) used the same [driver](batched.py), CPU, input bytes and graph executable at commit `8bcfd62`. For small requests the Linux runtime used anonymous files for transfer and a process descriptor to wait for exit. The timeout and executable checks remained enabled.

| Median across 30 rounds | 0.2.0a6 | 0.2.0a7 |
| --- | ---: | ---: |
| Separate products | 26.804 ms | 25.198 ms |
| Batched products | 3.443 ms | 1.840 ms |
| PyTorch | 0.233 ms | 0.241 ms |

These are consecutive runs. The batched Boros median fell by 46.6%. PyTorch still had 7.62× the throughput on the second run. The audit recomputes both records and checks their shared inputs, outputs and program hashes.

### Earlier method

Boros 0.2.0a6, Python 3.14.5, Linux x86-64, Intel Core i5-14400, binary64. All three methods ran on the same logical CPU with one thread. Each timing starts after the inputs, seed and gradient clearing are ready. It includes graph construction, forward evaluation, the seeded reverse pass and returned gradients. For Boros this includes checking the executable hash, process startup and moving the input and output bytes. Comparisons happen outside the timer. After a correctness run and three warm-ups per method, five blocks rotate all six possible execution orders. The table reports medians across 30 calls per method.

```sh
python3 -B benchmark/graph/audit.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 2 python3 -B benchmark/graph/batched.py /tmp/boros-batch.json
```

The audit only needs the standard library. Timing needs [the checked runtime](../../docs/runtime.md) and CPU PyTorch. Choose an available CPU in place of 2 if needed. Later changes to the runtime can change the timings.
