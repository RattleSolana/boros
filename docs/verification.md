# Verification in Boros

Boros targets x86-64 Linux with AVX2. Its proof-enabled build uses Rattle and AnTT. Its experimental build uses Rattle with `--unproved`. Results for one executable do not transfer to another build.

## What the proofs cover

| Target | Contract checked by the proof-enabled build |
| --- | --- |
| [`//rattle/boros`](../rattle/boros/src/lib.rt) | Tensor shapes and bounds, owned reshape, typed arithmetic, Linear training and in-memory serialization with no raw dimensions at the call site |
| [`//rattle/linalg`](../rattle/linalg/src/lib.rt) | Shape and numerical predicates, checked buffer copies, scalar dot, scalar and grouped SIMD row-major matmul, layouts, pointwise arithmetic, reductions, SGD, Linear forward and repeated training |
| [`//rattle/objective`](../rattle/objective/src/lib.rt) | Row-wise softmax, log-softmax, cross-entropy and the logit gradient in ordered binary64 arithmetic |
| [`//rattle/optim`](../rattle/optim/src/lib.rt) | One update of an immutable parameter, velocity, or first and second moments with supplied correction divisors |
| [`//rattle/batched`](../rattle/batched/specs/Lib.antt) | Ordered matrix products on stacked planes, including transposed products for both pullbacks |
| [`//rattle/attention`](../rattle/attention/specs/Lib.antt) | Row maxima and softmax over visible entries, including zero output for fully masked rows |
| [`//rattle/routing`](../rattle/routing/specs/Lib.antt) | Indexed gather, ordered scatter-add, row windows and their ordered accumulation, flat concatenation and splitting, first-maximum reduction and pullback. The host supplies the offset map or the base and row stride |
| [`//rattle/graph_math`](../rattle/graph_math/src/lib.rt) and [`//rattle/tape`](../rattle/tape/src/lib.rt) | Forward formulas, vector-Jacobian products and reverse accumulation in a specified binary64 order, including multiple paths to a shared node |
| [`//rattle/graph_steps`](../rattle/graph_steps/specs/Lib.antt) | A scalar loss, reverse pass, optional global L2 clipping and update at every step. This covers a sequence of graphs and a repeated graph with a separate block of optimizer rules per step |
| [`//examples/graph_train`](../examples/graph_train/README.md) | The entire training request and loss log plus final parameters and optimizer slots, or the bytewise XOR against a supplied claim, through EOF |
| [`//examples/graph`](../examples/graph/README.md) | Graph evaluation with selected values and gradients, or a complete optimizer update, from the input bytes through EOF to the emitted bytes |
| [`//examples/graph_session`](../examples/graph_session/README.md) | Framed input and output for graph evaluation, optimizer calls, complete training runs and bytewise replay. Each complete reply matches its own request. The output during a short write is a prefix of the checked response |
| [`//rattle/dense`](../rattle/dense/src/lib.rt) | Predictions and simultaneous updates of a stack using the original forward weights |
| [`//rattle/dense_codec`](../rattle/dense_codec/src/lib.rt) | Framed binary64 values and slots, byte-to-feature conversion and exact emitted state |
| [`//examples/dense_net` and companion programs](../examples/dense_net/README.md) | On success, the training request fixes the complete returned state. Verification checks every proposed byte and diagnosis reports the exact XOR mask. Inference supports normalized predictions and checked u16 class decisions |
| [`//rattle/checkpoint`](../rattle/checkpoint/src/lib.rt) | Exact BOROSLN1 encoding, acceptance and rejection by the decoder, and binary64 round trip including signed zero |
| [`//examples/workflow`](../examples/workflow/src/main.rt) | Whole x86 program using the public types, a four-output SIMD fit, rejected inputs, and the loss and parameters after saving and resuming. Exit code 0 |
| [`//examples/replay`](../examples/replay/src/main.rt) | Replay accepts two different schedules that reach the same checkpoint, rejects an inconsistent claim, an invalid rate and a truncated file, and checks continuation. Exit code 0 |
| [`//examples/linear_fit`](../examples/linear_fit/README.md) | A successful LIN1 request requires exact Linear training and the complete resulting checkpoint on stdout after EOF |
| [`//verify`](../verify/README.md) | A normal exit 0 requires standard input reads through EOF and a valid SGD transition for exactly the bytes received. Input format and checked output are specified in [AnTT](../verify/specs/Lib.antt). |
| [`//rattle/backward`](../rattle/backward/src/lib.rt) | Explicit matrix, broadcast, Linear, ReLU and summed squared error pullbacks, addition of shared gradients and simultaneous two-layer SGD |
| [`//examples/pullback`](../examples/pullback/src/main.rt) | Whole x86 program exercising gradient addition, ReLU at zero, rejected inputs and two training steps with both layers reloaded between them. Exit code 0 |
| [`//rattle/classification`](../rattle/classification/specs/Lib.antt) | Strict IEEE comparison in column order, earliest tie, in-range class IDs and exact counts for valid reference rows |
| [`//examples/classify_net`](../examples/classify_net/README.md) | Each successful CLS1 batch returns the selected classes for the supplied inputs and model, plus the correct count when references are present |
| [`//rattle/sequential`](../rattle/sequential/src/lib.rt) | Forward pass, simultaneous dense ReLU updates, ordered mini-batches, full layer-stack round trip and exact replay equivalence |
| [`//examples/sequential_fit`](../examples/sequential_fit/README.md) | Three-layer update with exact parameter checks, ordered two-batch training and inconsistent checkpoint rejection |
| [`//examples/permutation`](../examples/permutation/README.md) | Successful PRM1 output encodes the specified sequence of swaps, with every index occurring exactly once per epoch. The library also accepts every valid request. |
| [`//examples/indexed_fit`](../examples/indexed_fit/specs/Lib.antt) | The IDX1 request supplies a shared dataset. Successful output matches sequential training on the exact batches selected by each ordered list of indices, including repeats. |
| [`//examples/sequential_fit/train_net`](../examples/sequential_fit/train_net/specs/Lib.antt) | Normal exit 0 requires a valid FIT1 request, an end-of-input read and complete writes of the exact trained layers to stdout |
| [`//examples/indexed_verify_net`](../examples/indexed_verify_net/specs/Lib.antt) | Exit 0 requires EOF and equality between the entire IVR1 claim and the checkpoint obtained from its IDX1 schedule. |
| [`//examples/sequential_fit/verify_net`](../examples/sequential_fit/verify_net/specs/Lib.antt) | Normal exit 0 requires reading a complete SEQ1 request through EOF and a valid ordered training result with exact parameter bytes |
| [`//examples/sequential_fit/predict_net`](../examples/sequential_fit/predict_net/README.md) | Normal exit 0 ties the exact binary64 output scores to the PRD1 request and its decoded models |
| [`//rattle/momentum`](../rattle/momentum/specs/Lib.antt) | Velocity and parameter updates, synchronized two-layer momentum, full state encoding, round trip and replay |
| [`//examples/momentum_fit`](../examples/momentum_fit/README.md) | Restoring velocity reproduces uninterrupted training, resetting velocity gives a different answer, and a zero ReLU derivative can coexist with a moving parameter |
| [`//examples/sequential_fit/diff_net`](../examples/sequential_fit/diff_net/README.md) | Normal exit 0 requires a complete difference mask, one XOR byte for each submitted and replayed parameter byte after reading through EOF |
| [`//rattle/parallel`](../rattle/parallel/src/lib.rt) | Two concurrent output blocks for matmul, prediction and full-batch Linear training. The contracts give the exact ordered serial results for admissible pairs. |
| [`//examples/threads`](../examples/threads/README.md) | Both results against unsplit examples, a 128-column product, a 65-output fit and rejection when one block exceeds the numerical bounds. Exit code 0 |
| [`//examples/products`](../examples/products/src/main.rt) | Whole x86 program with checked and preconditioned calls, invalid inputs and specific matrix and update results. Exit code 0 |
| [`//examples/regression`](../examples/regression/src/main.rt) | Whole x86 program covering zero and repeated steps, bias-only regression, numerical rejection, an in-memory checkpoint and continued training. Exit code 0 |

The specifications live in [boros/specs](../rattle/boros/specs/Lib.antt), [linalg/specs](../rattle/linalg/specs/Lib.antt) and [checkpoint/specs](../rattle/checkpoint/specs/Lib.antt). The [arithmetic proof](../rattle/linalg/proofs/Accumulation.antt) bounds the magnitude of the first *i* accumulated terms by *i* times the per-term limit. Those bounds are representable, so rounding preserves each inequality. A product is rounded before adding it to the accumulator. Fusing the operations or changing the reduction order could give different answers.

[The SIMD proof](../rattle/linalg/proofs/Lanes.antt) treats adjacent columns as independent dot products. For each group of 16, 8, 4 or 2 output entries, it proves the same ordered result and bound as the scalar loop. For widths of 4, 8 or 16, two consecutive rows share a right-hand load and have separate accumulators. One trailing column uses the scalar loop. The numerical guards check groups of four values, then check up to three remaining values individually. Linear training uses this path for predictions and for both gradient products.

The [parallel row proof](../rattle/parallel/proofs/Lib.antt) splits the left matrix at a row boundary and joins the output in source order. The public parallel product and its serial counterpart share acceptance and result contracts. The two-thread totality condition is `2 < this-call.lock_limit`. The program may choose serial execution even with a two-thread budget. The [session](../examples/graph_session/README.md) specifies the exact payload after the optional four-byte prefix. Its successful exchanges must obey the same graph and training relations as the isolated programs. These checks say nothing about how much CPU time each thread received.

For larger dense products, [the tiled kernel](../rattle/linalg/proofs/Tiled.antt) copies one strip of 16 right-hand columns into a contiguous buffer and uses it across the left-hand rows. Each strip writes to its final position in the output. The proof covers those writes, the packed indices, leftover rows and columns and preservation of any preceding batch entries. The buffer uses at most 512 KiB.

[Sparse products](../rattle/linalg/proofs/Sparse.antt) scan four coefficients at a time and reuse one scratch row. If the first 16 entries contain at least 12 nonzeros, the row takes the dense path. Otherwise rows with at most 75% nonzeros can reuse an ordered list of coefficients across the output columns. Two independent groups of 16 can share one traversal of this list. For eligible weight gradients, [the transpose proof](../rattle/linalg/proofs/Left.antt) relates each strided column read to the corresponding entry of a materialized transpose. The kernel can gather the nonzero coefficients of that column directly. The contract requires exact equality with the same scalar left fold for every permitted right-hand matrix. [The zero-product lemma](../rattle/linalg/proofs/Zero.antt) handles both signs of zero. Starting at positive zero, an addition cannot produce negative zero because nonzero differences of representable binary64 values are at least one subnormal unit apart. An individual product can still round to negative zero. Only coefficients that compare equal to zero are omitted.

[Graph arithmetic](../rattle/graph_math/specs/Lib.antt) specifies binary64 comparisons and conditional selection. The [tape](../rattle/tape/specs/Lib.antt) excludes both parents of a comparison from its reverse pass. A selection gate passes a cotangent to its numeric input only at selected positions. Column reduction specifies a left-to-right sum for each row. Python chooses which operations to emit, including the shape and the two gates used for `where`.

| Quantity | Maximum absolute magnitude |
| --- | --- |
| General tensor operand | 2^500 |
| Product of two operands | 2^1000 |
| Dot product or matrix entry, up to 4,096 terms | 2^1012 |
| Sum, up to 16,777,216 operands | 2^524 |
| Elementwise add or subtract | 2^501 |
| ReLU | 2^500 |
| Raw pointwise SGD, including the learning rate as a bounded operand | 2^1001 |
| Accepted checked Linear parameters and checkpoint values | 2^200 |

The [training specification](../rattle/linalg/src/linear.rt) follows the binary64 recurrence for full-batch SGD on summed squared error. A run succeeds exactly when its inputs and every required transition are admissible. This contract permits rejection for a large intermediate even if cancellation would later bring the result back into range. It establishes neither convergence nor the accuracy of a real-number approximation.

The [checkpoint proof](../rattle/checkpoint/proofs/Roundtrip.antt) relates the exact byte stream to its decoded dimensions and values. It ends at memory. Ordinary-file I/O, persistence across crashes and the behavior of external writers are separate concerns.

The [transition contract](../rattle/boros/src/lib.rt) relates an initial layer, batch, rate and step count to claimed checkpoint bytes. A true result implies the run is admissible and the bytes equal the canonical result. The converse is also proved. This lets a verifier repeat a worker's calculation. The check requires the original inputs and costs a full replay. It cannot establish a worker's identity or distinguish two different runs yielding identical parameters.

The [standalone verifier](../verify/src/main.rt) adds an input protocol. It checks a claim for an arbitrary batch. Its success theorem is one-way. A reader can fail or wait indefinitely on an open stream. Only a normal exit 0 counts as acceptance. The separate CSV writer and worker carry no such proof.

The [network trainer and verifier](../examples/sequential_fit/README.md#reproduce-the-handwriting-model) share a [binary input format](../examples/sequential_fit/net_packet/specs/Lib.antt) for initial layers and batches. The trainer writes the computed layers to stdout. Its proof accounts for short writes. Consumers must wait for exit 0 before accepting any bytes.

The [network verifier](../examples/sequential_fit/verify_net/src/main.rt) checks every SGD step supplied on stdin, including layer and batch order. On the Optdigits recipe, a 271,749,328-byte request matches all 38,500 resulting parameter bytes. The [independent test](../check/sequential.py) flips the low bit of the final bias and requires rejection. A successful replay establishes the calculation for those supplied bytes. It cannot check how a CSV was collected, split, shuffled or labeled.

The [Python interface](runtime.md#what-replay-checks) selects an indexed or expanded request for fitting. During replay it checks the original ordered data digest and regenerates the schedule in Python. Indexed replay uses one call. Expanded replay passes the output of each checked chunk to the next. The shuffle, trainer, verifier, difference mask and predictor each have their own contract. The Python wrapper, scaling, phase selection, composition across invocations and interpretation of the bytes remain outside these contracts.

The [signed-run host](../boros_run/README.md) authenticates coordinator assignments and worker claims using Ed25519, checks an independently supplied head digest and calls the pinned verifier on each result and the merged layer. The proof covers each replay input. Signatures, control flow between invocations, key custody and the selection of the latest head require separate trust. A valid transcript shows consistency of the stated work. It supplies no hardware attestation.

The [three-worker classifier example](../examples/handoff/README.md) also checks an independently chosen recipe and the expected sender at each step. It uses separate local worker processes on one host. A correct signature on a numerical error still fails replay. A valid replay alone does not identify the worker or establish when it trained the model.

The [thread contracts](../rattle/parallel/specs/Lib.antt) keep both operands borrowed and read-only. Each thread computes its own complete outputs with no cross-thread reduction. Totality depends on the lock limit in Rattle's `thread::join`. A Linux thread creation failure can still abort the process. These guarantees apply to this decomposition and do not extend to arbitrary thread code or distributed execution.

The [thread benchmark](../benchmark/threads/README.md) is a separate proof-enabled build. Its serial-pair and threaded-pair branches have the same contract for numerical results. Timing and command-line I/O are unconfined. The proof makes no claims about speed, machine identity or the accuracy of timing records.

## What remains experimental

The older Rattle `nn` API, other `kernel` algorithms including `dot_wide`, the tape and Adam implementation in `nn`, `nn::Mlp`, normalization, callbacks, ordinary-file model persistence, cross-framework benchmarks and experimental example binaries run with proofs disabled. Their tests exercise real compiled code. A call into a library that also passes a proof-enabled build does not grant the unproved program the same theorem. Avoid untrusted input and special files. Use the recoverable interfaces in [the API guide](api.md) for supported inputs.

## Reproducing the checks

A fresh run writes the exact executable digests and the expected proof failures to `verified/proofs.json` under the chosen output directory.

Run [`scripts/check.sh`](../scripts/check.sh) on x86-64 Linux as shown in the [quick start](../README.md#run-the-proof). [`check/proof.py`](../check/proof.py) copies the proof sources to a new workspace and uses a fresh Bazel output base with one job, the locked module graph and no user rc files. It checks that each program has the same SHA-256 digest as its verdict, rejects a separate verdict axiom list and runs it. Each deliberate edit must trigger the expected theorem failure. Examples include skipping a product, repeating an epoch seed, decoding a row index incorrectly, omitting all training steps, writing to the wrong stream and comparing a claim to itself. It restores each source and repeats the positive build, checking the hashes again.

The independent tests cover products in baseline and optimized builds, finite differences, recoverable and legacy errors, repeated updates, signed zeros, malformed files and continuation after reload. PyTorch checks are available for [Linear](../check/fit.py), [autodiff](../check/autodiff.py) and [other models](../check/models.py). Benchmark setup and limitations are tracked [separately](../benchmark/README.md).

## Trust boundary

The [starter](starter.md#what-replay-means) can also train with a small, unproved Python implementation. It labels that engine separately. Use `boros project verify` with `--engine rattle` for an independent replay on the proof-enabled runtime.

The recorded [Rattle revision](../RATTLE_REVISION) is `3237c1496bb7566637d2bacf51c67d8c984d4e56`. The [compiler fingerprint](../RATTLE_COMPILER.sha256) is the SHA-256 of the x86 compiler used here. Bootstrap stages 4 and 5 produced identical bytes. The compiler binary itself has no theorem. A digest pins the binary and does not independently establish its origin.

Read [Rattle's threat model](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) at the pinned revision. Trust includes the source-to-MIR boundary, the checker and its implementation, the formal models and assumptions for the runtime, x86 and Linux, and the correspondence between those models and the execution host. Library proofs depend on caller contracts. Whole-program verdicts apply to the checked executable bytes. Resource exhaustion, hostile environments and hardware behavior outside the model remain limitations. There is no independent security audit.
