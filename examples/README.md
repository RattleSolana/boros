# Boros examples

For end-to-end training, start with a [dense network on MNIST](mnist/README.md), a [convolutional digit classifier](cnn/README.md) or a [Transformer that reverses sequences](sequence/README.md). For a first Rattle program, follow the [training walkthrough](../docs/walkthrough.md).

| What you want to do | Start here | Verification |
| --- | --- | --- |
| Recognize digits from the first 14 rows | [Streaming GRU](mnist/README.md#read-a-digit-one-row-at-a-time) | Checked training replay, checkpoint restart and PyTorch prediction comparison |
| Build tensors and train a Linear layer | [Typed workflow](workflow/README.md) | Proof-enabled |
| Verify a claimed checkpoint by recomputation | [Replay](replay/README.md) | Proof-enabled |
| Check an external training result | [Standard-input verifier](../verify/README.md) | Proof-enabled verifier, experimental CSV helper |
| Hand a classifier to the next worker | [Three signed checkpoints](handoff/README.md) | Trusted recipe and keys, checked numerical replay |
| Check signed jobs and resume on a second host | [Multi-party run](../boros_run/README.md) | Proof-enabled worker and replay, Python orchestration |
| Backpropagate through Linear and ReLU layers | [Two-layer update](pullback/README.md) | Proof-enabled |
| Resume SGD with momentum | [Optimizer state](momentum_fit/README.md) | Proof-enabled |
| Train two output blocks concurrently | [Threads](threads/README.md) | Proof-enabled |
| Locate checkpoint differences | [Replay and difference mask](sequential_fit/diff_net/README.md) | Proof-enabled mask, host annotations |
| Select class labels and count matches | [CLS1 classifier](classify_net/README.md) | Network output, first maximum and exact count per batch |
| Predict with a saved network | [PRD1 predictor](sequential_fit/predict_net/README.md) | Proof-enabled scores on stdout |
| Shuffle each row exactly once per epoch | [Checked shuffle](permutation/README.md) | Exact swaps and permutation proof |
| Send the data once and train by index | [Indexed trainer](indexed_fit/README.md) · [20-round comparison](../benchmark/indexed/README.md) | Checks the exact order of rows and updates |
| Train a network from bytes on stdin | [FIT1 trainer](sequential_fit/train_net/src/main.rt) | Proof-enabled input, computation and output |
| Verify an indexed training claim | [Indexed replay](indexed_verify_net/README.md) · [Measured comparison](../benchmark/replay/README.md) | 7,200 updates in one checked request |
| Train and replay dense networks | [Ordered mini-batches](sequential_fit/README.md) | Proof-enabled training and replay |
| Check scalar and SIMD arithmetic | [Products](products/README.md) | Proof-enabled |
| Inspect update rules, rejection and checkpoint bytes | [Regression](regression/README.md) | Proof-enabled |
| Read and write local models | [CLI](csv/README.md) · [File API](linear/README.md) | Experimental |
| Find one changed bit in a Transformer weight | [Graph training and replay](graph_train/README.md) | Checked updates and difference mask, host parameter names |
| Differentiate a graph with branches and shared weights | [Reverse mode and optimizer packets](graph/README.md) | Proof-enabled |
| Try the original Rattle autodiff demo | [Autodiff example](autodiff/README.md) | Experimental |
| Train, save and evaluate a neural network | [Digit classifier](classify/README.md) | Experimental |

The [`boros` API](../rattle/boros/src/lib.rt) and [`backward` functions](../rattle/backward/src/lib.rt) are proof-enabled. The [`nn` API](../rattle/nn/src/lib.rt), its original autodiff tape, extra layers, ordinary-file I/O in the CSV example and cross-framework benchmark use `--unproved`. Only use trusted inputs and ordinary files with those executables. See [proof scope and assumptions](../docs/verification.md).
