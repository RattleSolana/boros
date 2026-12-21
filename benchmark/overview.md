# Performance by workload

The checked Boros trainer took **342 ms** for [469 MNIST updates](mnist/README.md) with prepared data. PyTorch autograd took **577 ms** and Candle **1,279 ms**. With [every input nonzero](density/README.md), explicit PyTorch took **510 ms** and Boros **713 ms**. Boros led on the [small fixed-batch regression network](mlp/README.md). PyTorch led on [CNN and Transformer training](models/README.md) and five of six [matrix and gradient jobs](graph/README.md).

![Boros relative to PyTorch autograd across nine training jobs. Boros leads on prepared and fresh MNIST, the sparsest synthetic case and the small MLP. PyTorch leads on the other five jobs.](throughput.svg)

The [chart](throughput.py) divides the PyTorch autograd median by the Boros median. A value of 2× means Boros processes twice as many examples per second. PyTorch uses its default AdamW optimizer on the CNN and Transformer. The individual reports also include faster controls where available.

| Workload on one CPU thread | Boros | PyTorch autograd | Candle |
| --- | ---: | ---: | ---: |
| [MNIST, prepared](mnist/README.md) | **342.01 ms** | 577.38 ms | 1,279.26 ms |
| [MNIST, fresh data for Boros](mnist/README.md) | **392.41 ms** | 577.41 ms | 1,277.86 ms |
| [Same network, 100% nonzero features](density/README.md) | 712.77 ms | **574.99 ms** | 1,277.28 ms |
| [Same network, ~50% nonzero features](density/README.md) | 645.49 ms | **574.38 ms** | 1,277.68 ms |
| [Same network, ~10% nonzero features](density/README.md) | **278.02 ms** | 575.13 ms | 1,277.23 ms |
| [Small MLP, 16 fixed-batch updates](mlp/README.md) | **0.586 ms** | 2.368 ms | 0.773 ms |
| [Medium MLP, 16 fixed-batch updates](mlp/README.md) | 7.031 ms | **6.545 ms** | 10.899 ms |
| [CNN, per batch of 64 images](models/README.md) | 1.835 ms | **1.139 ms** | — |
| [Transformer, per batch of 32 sequences](models/README.md) | 12.414 ms | **3.508 ms** | — |
| [256 small products and both gradients](graph/README.md) | 0.551 ms | **0.199 ms** | — |
| [1,024 square product and both gradients](graph/README.md) | 197.25 ms | **109.96 ms** | — |

These are medians for binary64 on an i5-14400. The first five rows use `Sequential.fit`. The regression jobs repeat a fixed batch in a warm session. The CNN and Transformer jobs use eight successive batches and AdamW with dropout disabled. The matrix jobs use a warm session. Each report pins the revision measured. Each linked report also times a control, such as explicit PyTorch gradients (**519 ms** on prepared MNIST), the ordinary step loop or isolated processes. Replay is separate. A dash means the method was not timed.

On [one and two cores](graph/README.md#one-and-two-core-products), the 1,024-square 2-D product and both gradients took 211.74 and 145.17 ms in Boros, 110.01 and 56.81 ms in PyTorch. These are separate 2-D calls. The last two table rows above use stacked matrix inputs.

## Earlier experiments

In an optimized build with proofs disabled, Boros took **15.13 µs** for the small 20-step Linear fit below on one CPU thread. PyTorch led the 64 × 64 matrix product at **9.78 µs**. These workloads include different amounts of framework and language overhead.

![Median times in microseconds for Boros, Candle, NumPy and PyTorch respectively. The fit took 15.13, 65.97, 153.83 and 307.16. Matrix multiplication took 15.20, 10.07, 11.86 and 9.78.](../docs/assets/comparison.png)

The following experiments separate framework overhead, threading and the cost of training a complete neural network.

| Question | Result on the same CPU |
| --- | --- |
| [How fast was the earlier MNIST trainer?](mnist/README.md) | With data prepared, Boros took **516 ms**, explicit PyTorch **519 ms**, PyTorch autograd **578 ms** and Candle **1,278 ms**. Including Boros data preparation took **593 ms**. All 101,770 parameters agreed within 5.56 × 10⁻¹⁶. |
| [What if PyTorch runs the loop in C++?](compiled/README.md) | For 20 explicit SGD updates at 32 × 16 × 8, Boros took **15.15 µs** against **53.16 µs** for C++ ATen with buffer reuse. C++ ATen won the 64 × 64 product, **9.12 µs** to **15.21 µs**. |
| [When does a second core help?](threads/README.md) | The proof-enabled Boros driver measured **362.47 µs** for 20 updates at 64 × 64 × 64 against **692.51 µs** serial. At 32 × 16 × 8, serial won the short fit. |
| [Can we replay the same updates with less data?](replay/README.md) | Replay input fell from **272.37 MB** to **3.33 MB**. Median verification time fell from **1,128 ms** to **618 ms** in 12 paired runs. |
| [Which digit trainer is fastest with identical shuffling?](permutation/README.md) | Across 24 rounds, explicit PyTorch took **357 ms**, Boros with a checked shuffle and indexed trainer **551 ms** and PyTorch autograd **709 ms**. Boros achieved **1.29×** autograd throughput, below the 1.5× target. |
| [How long did the original digit trainer take?](digits/README.md) | From CSV through 120 epochs to a saved model, explicit PyTorch took **479 ms**, the experimental Boros tape **541 ms**, PyTorch autograd **839 ms** and the proof-enabled Boros trainer **869 ms**. All four predicted the same 1,797 digits. |

The small cross-framework Linear fits above use explicit gradients and single-threaded binary64 arithmetic. The [benchmark report](README.md) covers reverse-mode differentiation, a C control, both Boros build modes and the [raw samples](results.json). The results do not establish general framework parity.
