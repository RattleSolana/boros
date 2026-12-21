# Repeated SGD updates in a custom MLP

[Session rounds](worker.json) · [Earlier rounds](results.json) · [Fixture and order](workload.py) · [Python driver](measure.py) · [Candle worker](candle/src/main.rs) · [Scalar audit](audit.py)

How much does it cost to train a two-layer regression network through each framework's public API? Each job repeats one resident batch for 16 SGD updates at 0.05. Every method returns all 16 pre-update mean squared errors and both layers' final weights and biases. The small job has 64 rows and widths 32 → 32 → 8, with 1,320 parameters. The medium job has 128 rows and widths 128 → 128 → 32, with 20,640 parameters. Both use a hidden ReLU, a linear output and binary64 arithmetic.

## Training through a warm session

[Boros 0.2.0a19](https://github.com/RattleSolana/boros/tree/009f2fc) can run both training and replay inside `with boros.session():`. Each call supplies its own model and data. Only the process persists. The table shows median milliseconds for 16 updates over 32 rounds. The final two rows time replay separately.

| Method | Small | Medium |
| --- | ---: | ---: |
| Boros `backward` and `step`, new processes | 19.040 | 41.900 |
| Same loop in a warm session | 4.040 | 14.535 |
| Boros `optimizer.run([loss] * 16)` in a warm session | 1.152 | 8.601 |
| Boros `optimizer.run(loss, repeat=16)` in a warm session | **0.586** | 7.031 |
| PyTorch autograd | 2.368 | **6.545** |
| Candle autograd | 0.773 | 10.899 |
| Replay ordinary schedule | 0.618 | 9.191 |
| Replay repeated graph | 0.388 | 6.990 |

On the small network, the repeated Boros graph delivered **4.04× PyTorch throughput** and **1.32× Candle**. PyTorch led the medium job by 7.4% in throughput. Both rankings held in every paired round. The workload uses the same batch 16 times, so it measures a fixed training schedule. For changing inputs see the [CNN and Transformer comparison](../models/README.md).

## Earlier results with separate training processes

Median milliseconds per **16-update job** on one logical CPU. Parentheses give the 25th and 75th percentiles across 32 rounds, using inclusive interpolation. The last two rows time an additional check of an existing result.

| Method | Small | Medium |
| --- | ---: | ---: |
| Boros `backward` and `step` | 18.845 (18.806–18.917) | 41.495 (41.362–41.855) |
| Same loop in `boros.session()` | 4.025 (4.010–4.048) | 14.655 (14.617–14.707) |
| Boros `optimizer.run([loss] * 16)` | 1.816 (1.802–1.839) | 11.004 (10.892–11.124) |
| Boros `optimizer.run(loss, repeat=16)` | 1.094 (1.079–1.127) | 8.299 (8.207–8.448) |
| PyTorch autograd | 2.346 (2.315–2.393) | **6.551** (6.518–6.579) |
| Candle autograd | **0.778** (0.768–0.799) | 10.943 (10.886–11.061) |
| Replay ordinary schedule | 1.231 (1.215–1.240) | 11.336 (11.285–11.527) |
| Replay repeated graph | 0.886 (0.868–0.907) | 8.373 (8.146–8.426) |

Candle led on the small network and PyTorch led on the medium one. The repeated Boros graph delivered **2.14× PyTorch throughput** on the small job and **0.79×** on the medium job. Against Candle the ratios were **0.71×** and **1.32×**. The order of those three methods held in all 32 paired rounds of each job.

The repeated graph is useful when the batch and masks stay fixed. Each step still computes a new loss and gradient at the current parameters. Boros sends the constants once and retains a separate update rule per step. That shrank the [replay request](../../docs/autograd.md#replay-custom-training) from 345,666 to 35,616 bytes on the small job and from 2,793,986 to 333,536 on the medium job. For new minibatches or fresh dropout masks, pass a sequence of losses. For inspecting gradients between steps, use the interactive loop.

Replay starts from the recorded request in memory. It checks a reference digest, reruns all 16 updates and compares every result byte. The reference digest comes from the local fixture. For a third-party submission, use your own assignment digest.

## Measurement boundary

The [fixture](workload.py) uses seed 1709 for synthetic inputs, targets and both layers. Each implementation receives the same row-major binary64 values, with weights in output-by-input order. Fresh variables and a plain SGD optimizer are ready before the clock starts. Timings exclude imports, data generation, fixture reads, model initialization, parameter extraction and comparison. Each timed training call includes loss logging, forward and reverse evaluations and parameter updates.

- **Boros step** builds a lazy graph per update, clears gradients, calls `backward()` to evaluate it and applies `step()`. The timer includes validating executable digests, starting two checked processes per update and transferring the graph, gradients, parameters and updates.
- **Boros session** runs the same loop in a warm checked process. The timer includes request construction and transfers. The worker starts outside the timed loop.
- **Boros run** constructs one symbolic objective inside the timer, repeats it 16 times and reads the loss log. The checked program reevaluates the graph against the updated leaves on each step. The timer includes packing the constants once per step or once per job with `repeat`, transfers, committing the updated leaves and recording the in-memory trace. The earlier measurement includes a process launch and executable check. The newer one uses the warm worker for training and replay.
- **PyTorch** runs an eager Python loop with `nn.Sequential`, `nn.MSELoss`, autograd and `optim.SGD`. The timer includes `zero_grad(set_to_none=True)`, `backward()`, `step()` and `item()` each time.
- **Candle** runs eager Rust calls to `Linear`, `relu`, `loss::mse` and `SGD::backward_step`. A resident Rust process measures the loop with `Instant`. The Python harness sends a request and reads the result outside that clock.

An untimed NumPy implementation computes gradients explicitly. Against this control the largest absolute difference was 1.17 × 10⁻¹⁵ for losses and 2.78 × 10⁻¹⁷ for parameters. All four Boros paths agree byte for byte with independent scalar loops. Every subsequent call must reproduce its own initial output digest. A changed final parameter byte must be detected by replay.

After the correctness pass, each method warms up twice. Four eight-round blocks balance position and immediate predecessor across six training methods and two replay checks. Each entry in `rounds_ns` is an ordered list of method names and elapsed nanoseconds. No samples are trimmed.

## Reproduce

The earlier record used [Boros 0.2.0a16](https://github.com/RattleSolana/boros/tree/23393d7), Linux x86-64, Python 3.14.5, NumPy 2.5.0, PyTorch 2.16.0+cpu with MKL, and Candle 0.11.1 compiled with Rust 1.100.1 for the local CPU. The machine was an Intel Core i5-14400 with logical CPU 10 selected, SMT sibling 11 and the powersave governor. Clock frequency and other host activity can vary. The record includes hashes of the source files, native executables, input fixtures and outputs.

From the repository root, run the standard-library audit with `python3 -B benchmark/mlp/audit.py`. It checks the archived report digest, measurement code, regenerated inputs, order, medians and exact Boros loss and parameter bytes.

For a new measurement, set up the [checked runtime](../../docs/runtime.md#build-once), CPU PyTorch, NumPy and Rust. Choose an available CPU and a new output filename.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 CANDLE_NUM_THREADS=1 CANDLE_CPU_AFFINITY=0
export RUSTFLAGS="-C target-cpu=native"
export CARGO_TARGET_DIR="$PWD/target/mlp"
cargo build --release --locked --jobs 2 --manifest-path benchmark/mlp/candle/Cargo.toml
python3 -B benchmark/mlp/measure.py --cpu 10 --blocks 4 \
    --candle "$CARGO_TARGET_DIR/release/boros-mlp-candle" --out /tmp/mlp-sample.json
python3 -B benchmark/mlp/audit.py /tmp/mlp-sample.json
```
