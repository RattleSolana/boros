# When do two threads pay off?

On the tested Intel Core i5-14400, **64 × 64 × 64** training took **362.47 µs for 20 updates** with two CPU cores available. The faster serial Boros option took **692.51 µs**. All 12 rounds favored the threaded fit. The smaller **32 × 16 × 8** task took **20.52 µs** with threads and **15.00 µs** in one layer. Keep that short fit serial.

For the smaller model, **48 steps** was the first sampled win. The threaded median was slower at 32 steps. This brackets the crossover on this machine. CPU choice, load and tensor shapes can move it. With both threads restricted to one CPU, the threaded median never beat the fastest serial median.

![Two-core training beats the faster serial median at the first measured 64 × 64 step, and from 48 sampled steps for 32 × 16 × 8. One CPU shows no median speedup.](speedup.svg)

[Run the Rattle example](../../examples/threads/README.md) · [View all 1,128 trials](results.json) · [Read the timing driver](src/main.rt) · [Audit the record](validate.py)

## Complete fits

Median **microseconds per call** across 12 rounds. Each shape is rows × inputs × outputs. The times in the first three columns all use the same two-CPU affinity.

- **Whole** trains one `boros::Linear` with all outputs. A single layer supports up to 64 outputs.
- **Serial** trains two equal output blocks one after the other.
- **Threads** trains those same blocks with [`parallel::fit`](../../rattle/parallel/src/lib.rt), including starting and joining one thread per complete fit.
- **Speedup** divides the smaller available serial median by the threaded median. **Wins** counts rounds in which threading beat every available serial method. **One CPU** repeats the ratio with all methods restricted to a single logical CPU.

| Shape | Steps | Whole | Serial | Threads | Speedup | Wins | One CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 × 16 × 8 | 1 | 1.02 | 1.50 | 10.93 | 0.093× | 0/12 | 0.115× |
| 32 × 16 × 8 | 20 | 15.00 | 19.76 | 20.52 | 0.731× | 0/12 | 0.543× |
| 32 × 16 × 8 | 32 | 23.78 | 31.06 | 25.91 | 0.918× | 0/12 | 0.609× |
| 32 × 16 × 8 | 48 | 35.51 | 46.24 | 33.70 | 1.054× | 10/12 | 0.654× |
| 32 × 16 × 8 | 64 | 47.15 | 61.58 | 41.35 | 1.140× | 12/12 | 0.674× |
| 32 × 16 × 8 | 96 | 70.57 | 91.81 | 56.39 | 1.252× | 11/12 | 0.702× |
| 32 × 16 × 8 | 128 | 93.80 | 121.98 | 72.31 | 1.297× | 12/12 | 0.716× |
| 32 × 16 × 8 | 256 | 188.26 | 244.21 | 137.78 | 1.366× | 11/12 | 0.741× |
| 64 × 64 × 64 | 1 | 37.28 | 38.38 | 29.16 | 1.278× | 11/12 | 0.814× |
| 64 × 64 × 64 | 2 | 73.00 | 73.74 | 47.89 | 1.524× | 12/12 | 0.892× |
| 64 × 64 × 64 | 4 | 142.62 | 142.50 | 83.99 | 1.697× | 12/12 | 0.944× |
| 64 × 64 × 64 | 20 | 699.04 | 692.51 | 362.47 | 1.911× | 12/12 | 0.982× |
| 64 × 64 × 64 | 128 | 4450.18 | 4399.24 | 2249.76 | 1.955× | 12/12 | 0.993× |
| 64 × 64 × 128 | 1 | — | 74.43 | 48.27 | 1.542× | 12/12 | 0.900× |
| 64 × 64 × 128 | 2 | — | 146.40 | 84.87 | 1.725× | 12/12 | 0.942× |
| 64 × 64 × 128 | 20 | — | 1398.27 | 718.65 | 1.946× | 12/12 | 0.987× |
| 64 × 64 × 128 | 128 | — | 8896.96 | 4504.02 | 1.975× | 12/12 | 0.998× |

## Reproduce

To check the published record and figure using only Python 3.11 or later, run these commands from the Boros root.

```sh
python3 -B benchmark/threads/validate.py
python3 -B benchmark/threads/test_validate.py
```

To measure your own machine, follow the [compiler setup](../../README.md#run-the-proof). Use x86-64 Linux with AVX2 and at least two physical cores available to your process. The [runner](run.py) checks the pinned compiler digest, builds with one Bazel job, and requires a fresh output path.

```sh
run=$(mktemp -d)
python3 -B benchmark/threads/run.py "$RATTLE" "$run/results.json"
python3 -B benchmark/threads/validate.py "$run/results.json"
python3 -B benchmark/threads/plot.py "$run/results.json" > "$run/speedup.svg"
```

## Method and verification

The host ran Linux 7.0.11 on an Intel Core i5-14400. Linux CPU IDs 0 and 2 belonged to distinct physical cores with the same reported maximum frequency. The one-CPU control used CPU 0. Process affinity limits scheduling to those CPUs. It does not reserve the cores or force a particular assignment of the two threads.

Each run starts with zero weights and bias. It applies full-batch gradient descent on summed squared error with learning rate 0.001. Input element *i* is `((i % 19) - 9) / 8` and target element *i* is `((i % 13) - 6) / 8`, both in the original row-major layout. The split changes only the output columns.

The runner rotates workload order, alternates the CPU control and balances every method permutation across rounds. Each trial uses a fresh process with four discarded warm-ups, then keeps at least four runs and at least 20 ms of accumulated fit time. Rattle's monotonic clock surrounds each fit. The measurement includes API checks, allocations and thread startup where applicable. Process launch, input construction, serial reference fits, checkpoint comparison and printing are outside the timer. The raw record includes each trial's repetition count, accumulated nanoseconds and checkpoint digest.

Across **1,150,622 timed fits**, the driver compared every returned model byte for byte with a serial reference after stopping the clock. Python independently replayed the full unsplit recurrence, including all 128 outputs, and checked the complete checkpoints for each trial. The validator repeats this calculation, verifies source hashes, order, durations, output digests, medians and ratios. The [tests](test_validate.py) also reject deliberate changes to the evidence.

The [O3 build](BUILD.bazel) disables optimizer fallback. Its executable matched the Rattle verdict byte for byte. AnTT checked the [dispatch contract](src/main.rt) for serial and threaded pairs against the same ordered training recurrence and rejection conditions. Substituting the right targets for the left in the serial branch failed the theorem check. Restoring the source recovered the same binary hash. The clock and command-line harness use unconfined I/O. These are measurements of Boros on one host, with no proof of elapsed time, scheduling, host identity or performance on other frameworks. See the [verification boundary](../../docs/verification.md).
