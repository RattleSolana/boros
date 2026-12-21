# Two output blocks, one input batch

Use [`parallel`](../../rattle/parallel/src/lib.rt) with [`boros::Tensor` and `Linear`](../../rattle/boros/src/lib.rt) when target columns can be trained independently. Each call starts one thread for the left block, evaluates the right block on the caller, and waits for both. The return order is always left then right.

## Run the example

Follow the [compiler setup](../../README.md#run-the-proof) for x86-64 Linux with AVX2. From the Boros root, run

```sh
export RATTLE="${RATTLE:-../rattle}"
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/threads
./bazel-bin/examples/threads/threads && echo 'Both blocks match'
```

The [checked program](src/main.rt) compares one left and two right columns with a single three-output computation. It also fits and evaluates 65 outputs, multiplies into two 64-column tensors, and checks that a failed update on one side rejects the entire fit.

See the [measured crossover](../../benchmark/threads/README.md) before choosing a threaded fit. In the two-core run, 20 updates on 32 × 16 × 8 were faster serially. The same number of updates on 64 × 64 × 64 was 1.91× faster with two threads.

## Split columns, keep the reduction order

Given two training rows with three targets each, store the first column as `[3, -1]` and the remaining columns as `[-2, 5, 0, -1]`. Each block has its own row stride. Keep the whole input batch on both sides.

```rust
let Some(x) = Tensor::cpu(&[1.0, -1.0], 2, 1) else { return 1; };
let Some(yl) = Tensor::cpu(&[3.0, -1.0], 2, 1) else { return 2; };
let Some(yr) = Tensor::cpu(&[-2.0, 5.0, 0.0, -1.0], 2, 2) else { return 3; };
let Some(left) = Linear::zeros(1, 1) else { return 4; };
let Some(right) = Linear::zeros(1, 2) else { return 5; };

let Some((a, b)) = parallel::fit(&x, &left, &yl, &right, &yr, 0.125, 2) else { return 6; };
let Some((p, q)) = parallel::forward(&x, &a, &b) else { return 7; };
```

After two steps the weights are `[1.5]` and `[-0.75, 2.25]`. To read a prediction row *i*, take `p.values()[i]` followed by `q.values()[2*i]` and `q.values()[2*i + 1]`. Concatenating the two flat buffers would scramble the row order.

| Call | Left and right inputs | Success |
| --- | --- | --- |
| `parallel::matmul(x, l, r)` | Two right operands with as many rows as `x` has columns | Pair of products |
| `parallel::forward(x, l, r)` | Two Linear layers sharing the input width | Pair of predictions, each with its own bias |
| `parallel::fit(x, l, yl, r, yr, rate, steps)` | Two Linear layers, their matching targets and a common training schedule | Pair of updated layers |

Inputs are borrowed. Every tensor dimension is at most 64. Each Linear layer has 1 to 64 outputs, so the pair can represent up to 128. A rejected shape, rate or numerical update gives `None` with the original models unchanged. The entire fit uses one fork, even for many steps.

## What is checked

The [contracts](../../rattle/parallel/specs/Lib.antt) use the serial Boros specifications. When both blocks are valid, the proof fixes the exact ordered pair of serial results. Success also implies both blocks met their checks. Swapping the returned fit models makes the theorem checker reject the public `accepts` postcondition. No worker combines partial sums from another thread, so each dot product and gradient keeps its binary64 order. This covers full-batch squared-error training with independent outputs. The example compares against an unsplit computation for concrete inputs. There is no theorem here for arbitrary ways of splitting a model, reductions across workers, or remote workers.

The totality condition `2 < this-call.lock_limit` comes from Rattle's `std::thread::join`. Thread startup can dominate small calls. Linux can schedule both threads on the same CPU. If Linux refuses a new thread, the standard library aborts the process. The [verification boundary](../../docs/verification.md) still applies.

For a separate executable check, run

```sh
python3 -B check/threads.py "$RATTLE"
```

The [test](../../check/threads.py) builds unproved baseline and optimized binaries. It compares output bits with a serial Python calculation over all columns, including 128-column training, and checks model bytes against separate serial fits. It restricts execution to one available CPU and repeats with the full allowed set when possible.
