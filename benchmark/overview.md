# Performance by workload

The checked Boros trainer took **354 ms** for [469 MNIST updates](mnist/README.md) with prepared data. PyTorch autograd took **576 ms** and Candle **1,279 ms**. With [every input nonzero](density/README.md), explicit PyTorch took **510 ms** and Boros **713 ms**. PyTorch was faster on five of six [matrix and gradient jobs](graph/README.md), and Candle led on the [smaller regression network](mlp/README.md).

| Workload on one CPU thread | Boros | PyTorch autograd | Candle |
| --- | ---: | ---: | ---: |
| [MNIST, prepared](mnist/README.md) | **353.93 ms** | 576.48 ms | 1,278.52 ms |
| [MNIST, fresh data for Boros](mnist/README.md) | **400.48 ms** | 576.50 ms | 1,278.35 ms |
| [Same network, 100% nonzero features](density/README.md) | 712.77 ms | **574.99 ms** | 1,277.28 ms |
| [Same network, ~50% nonzero features](density/README.md) | 645.49 ms | **574.38 ms** | 1,277.68 ms |
| [Same network, ~10% nonzero features](density/README.md) | **278.02 ms** | 575.13 ms | 1,277.23 ms |
| [Small MLP, 16 fixed-batch updates](mlp/README.md) | 1.094 ms | 2.346 ms | **0.778 ms** |
| [Medium MLP, 16 fixed-batch updates](mlp/README.md) | 8.299 ms | **6.551 ms** | 10.943 ms |
| [256 small products and both gradients](graph/README.md) | 0.551 ms | **0.199 ms** | — |
| [1,024 square product and both gradients](graph/README.md) | 197.25 ms | **109.96 ms** | — |

These are medians for binary64 on an i5-14400. The Boros rows use `Sequential.fit`, `optimizer.run(loss, repeat=16)` and a warm `session()` respectively. Each linked report also times a control, such as explicit PyTorch gradients (**518 ms** on prepared MNIST), the ordinary step loop or isolated processes. Replay is separate. A dash means the method was not timed.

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
