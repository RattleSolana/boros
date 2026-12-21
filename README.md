<p align="center">
  <img src="assets/boros.jpg" width="112" height="112" alt="Boros, a pixel-art ouroboros on terracotta">
</p>

<h1 align="center">Boros</h1>

<p align="center"><strong>A machine learning framework in Rattle with a formally verified CPU core.</strong></p>

<p align="center">
  <a href="docs/runtime.md">Python and CLI</a> ·
  <a href="#run-the-proof">Build</a> ·
  <a href="docs/api.md">API</a> ·
  <a href="docs/verification.md">Proofs</a> ·
  <a href="benchmark/README.md">Benchmarks</a> ·
  <a href="#use-your-own-data">CSV example</a> ·
  <a href="examples/mnist/README.md">MNIST</a> ·
  <a href="examples/cnn/README.md">CNN</a> ·
  <a href="examples/sequence/README.md">Transformer</a> ·
  <a href="#recognize-handwritten-digits">Optdigits</a>
</p>

Train a neural network, save its parameters and check someone else's result by replaying the updates. Rattle checks proofs about the x86 executables that train, verify and predict.

**[98.00% on MNIST.](examples/mnist/README.md)** A 784 → 128 → 10 network classified 9,800 of 10,000 test images correctly. After a save and restart, every weight, bias and momentum value matched uninterrupted training. Changing one bit of momentum left all 100,000 scores identical. [Replay found the bit](examples/mnist/evidence.json) in the velocity of digit 9’s output bias.

**[Three local workers trained one network.](examples/handoff/README.md)** Each trained for 40 epochs. All 38,500 parameter bytes matched uninterrupted training. Then the last worker signed a checkpoint with [one flipped bit](docs/one-bit.md). Every test prediction stayed the same. Replay rejected the checkpoint and [located the bit](examples/sequential_fit/diff_net/README.md) in the bias for digit 9.

**CPU alpha** · x86-64 Linux with AVX2 · binary64 · [tensors up to rank eight](docs/autograd.md) · Rattle matrices up to 4,096 × 4,096 · dense layers up to 4,096 wide · [Apache-2.0](LICENSE)

## Try it with Python

Build the pinned programs once on x86-64 Linux with AVX2. Python 3.11 or newer can then install the verified executables and the host API together in a virtual environment.

```sh
sh scripts/build-runtime.sh "$RATTLE"
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps .
.venv/bin/boros doctor
```

The [offline wheel instructions](docs/runtime.md#install-an-offline-wheel) cover moving this installation to a machine without the compiler. You can also use the source checkout directly after the build. Try training a two-layer network on XOR.

```python
from boros import Sequential

x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]
model = Sequential(2, 8, 2, classifier=True).fit(x, y, epochs=200, lr=0.1)
assert model.verify(x, y)
print(model.predict(x))  # [0, 1, 1, 0]
```

For a [custom training loop](docs/autograd.md), use `boros.nn`. A shared layer can appear on multiple paths. The checked reverse pass adds each contribution before the optimizer updates that parameter.

```python
import boros as b
from boros import nn, optim

b.manual_seed(13)
net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 2))
optimizer = optim.AdamW(net.parameters(), lr=0.05)
x = b.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
for _ in range(60):
    optimizer.zero_grad()
    loss = nn.functional.cross_entropy(net(x), [0, 1, 1, 0])
    loss.backward()
    optimizer.step()
```

A [causal Transformer](examples/sequence/README.md) learned to reverse six-digit strings. It generated **512 of 512** held-out answers correctly, one digit at a time. [PyTorch loaded the same checkpoint](examples/sequence/check_torch.py) and reproduced all 3,072 digits.

The [convolutional classifier](examples/cnn/README.md) uses two image convolutions, max pooling, dropout and AdamW. It scored **97.27%** on the UCI Optdigits test split. A restart partway through a shuffled epoch reproduced all 343 remaining losses, every checkpoint byte and [all 17,970 test scores](examples/cnn/evidence.json).

The [spiral classifier](examples/graph/spirals.py) uses a residual connection and reuses one layer twice. It classified 597 of 600 held-out synthetic points correctly. Python constructs the graph and connects the [checked forward, backward and optimizer requests](examples/graph/README.md).

[Move weights between Boros, PyTorch and Candle](docs/weights.md) with SafeTensors. A custom training snapshot can also carry optimizer state and the Boros random generator. To verify the entire training schedule, use the recorded dense trainer.

For larger networks, [use dense v2](docs/runtime.md#dense-v2). Choose SGD with momentum, Adam or AdamW. The checkpoint includes every velocity or moment and the update count. Replay compares all of them, even when a changed slot leaves every current prediction intact.

```python
from boros import Sequential, optim
from boros.datasets import mnist

images, labels = mnist("data", download=True)
model = Sequential(784, 128, 10, classifier=True, loss="cross_entropy",
                   optimizer=optim.SGD(lr=0.05, momentum=0.9), scale=255)
data = model.prepare(images, labels)
trained = model.fit(data, epochs=12, batch_size=128)
assert trained.verify(data)
```

The [runtime guide](docs/runtime.md) covers saving, resuming, verification and signing. Python handles the data and calls proof-enabled Rattle programs for training, replay and prediction.

## Train, save and resume

The [proof-enabled example](examples/workflow/src/main.rt) learns `y = 2x + 1` from two observations. It starts at zero, takes four full-batch SGD steps and writes a 26-byte checkpoint in memory. The fifth step uses the decoded parameters.

```rust
use boros::{Linear, Tensor};

// Inside the example's main function, each failure has a distinct exit code.
let Some(x) = Tensor::cpu(&[1.0, -1.0], 2, 1) else { return 1; };
let Some(y) = Tensor::cpu(&[3.0, -1.0], 2, 1) else { return 2; };
let Some(model) = Linear::zeros(1, 1) else { return 3; };
let Some(fitted) = model.fit(&x, &y, 0.125, 4) else { return 4; };

let bytes = fitted.to_bytes();
let Some(saved) = Linear::from_bytes(&bytes) else { return 9; };
let Some(next) = saved.fit(&x, &y, 0.125, 1) else { return 10; };
```

![The sum of squared errors falls from 10 to 0.0390625 at step four and 0.009765625 after reload. The final weight is 1.9375 and bias is 0.96875.](assets/workflow.png)

The proof checks these results for the example. The library contracts establish the binary64 update rule and bit-preserving checkpoint round trip for supported inputs. A training run can reject invalid shapes, nonfinite values or an out-of-range intermediate. The proof makes no claim that every dataset will converge.

### Keep the optimizer state

With momentum, two models can have identical weights and still take different next steps. The [checked momentum example](examples/momentum_fit/README.md) saves the velocities, learning rate, momentum coefficient, update count and layer. Reloading the whole state gives a weight of **0.5** after the next update. Resetting the velocity gives **0.375**.

### Check another worker's result

Given a starting layer and the intended training inputs, [replay a claim](examples/replay/README.md) before accepting a checkpoint.

```rust
let accepted = model.check_transition(&x, &y, 0.125, 4, &bytes);
```

Replay checks every output byte by repeating the updates. The [standalone verifier](verify/README.md) accepts new batches and checkpoints on standard input without recompilation. Its proof covers the input bytes read and the conditions for returning success. Two different learning rates and step counts can produce identical weights. To learn which history a worker claims, you also need a record of the run.

[Exchange a signed run](boros_run/README.md) to record the coordinator's assignment and each worker's answer. A recipient can verify the signatures, replay every update from zero and resume from an independently pinned checkpoint digest. The demo uses two local [proof-enabled workers](examples/linear_fit/README.md) and a separately built verifier. The Python orchestration and signing sit outside the Rattle proof.

For a neural network, [submit a signed continuation](docs/submissions.md) with `boros submit`. The recipient runs `boros verify-submission` with the original checkpoint, worker public key, training data and expected settings. The command prints the new checkpoint digest only after both the parent and the update pass replay.

### Share a batch across two threads

[Split the output columns](examples/threads/README.md) to run two matrix products, forward passes or full training runs in parallel. Each thread keeps complete dot products. On success, the result is the ordered pair of serial answers, regardless of which finishes first. The two blocks can hold up to 128 outputs together.

### Go beyond a single layer

The [two-layer example](examples/pullback/README.md) fits `y = 2|x|` with a ReLU hidden layer. Its proof checks the gradient formulas, updates both layers from the same forward pass and resumes from their encoded parameters. One SGD step reduces summed squared error on the three examples from **2 to 0.5185546875**.

```rust
use backward::{mlp_forward, mlp_step};

let Some((a, b)) = mlp_step(&first, &second, &x, &y, 0.0625) else { return 1; };
let Some(prediction) = mlp_forward(&a, &b, &x) else { return 2; };
```

For deeper models, [train a stack of up to 64 Linear layers](examples/sequential_fit/README.md) with ReLU between layers. Supply a sequence of batches and learning rates. The standalone network verifier reads the initial layers, ordered updates and a claimed output, then checks the entire parameter stream.

## Run the proof

Use x86-64 Linux with AVX2, Git, GCC, Bash, the GNU command-line tools, Python 3.11+ and Bazelisk installed as `bazel`. The [Bazel version](.bazelversion) is pinned. Boros uses a bootstrapped compiler at `$RATTLE/rattle/build/rattle`.

<details>
<summary><strong>Starting from scratch? Get the pinned Rattle compiler</strong></summary>

Install rustup and read the [upstream bootstrap instructions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source). The first bootstrap requires network access and can take several hours. Upstream recommends 32 GiB of memory for this step.

```sh
git clone https://github.com/RattleSolana/boros.git
cd boros
export RATTLE="$(dirname "$PWD")/rattle"
git clone https://github.com/anthropics/rattle.git "$RATTLE"
git -C "$RATTLE" checkout --detach "$(cat RATTLE_REVISION)"
(cd "$RATTLE/antt" && rustup target add x86_64-unknown-linux-musl)
(cd "$RATTLE/rattle" && ./bootstrap.sh)
```

</details>

From the Boros root, point `RATTLE` at the root of your [pinned checkout](RATTLE_REVISION) and run

```sh
export RATTLE="${RATTLE:-../rattle}"
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/workflow
./bazel-bin/examples/workflow/workflow && echo 'Verified training and reload passed'
```

The program is silent on success. The full release check builds the proof-enabled executables in a fresh workspace, compares their bytes with Rattle's verdicts, runs them and checks that deliberate mistakes fail for the expected reasons.

<details>
<summary><strong>Run the full check and audit the benchmark</strong></summary>

```sh
run=$(mktemp -d)
sh scripts/check.sh "$RATTLE" "$run/artifacts"
(cd "$run/artifacts" && sha256sum --check SHA256SUMS)
sh scripts/audit-benchmarks.sh
```

The output directory must be new. Omit the second argument to `scripts/check.sh` for a disposable check. This requires a clean Rattle checkout and the recorded [compiler digest](RATTLE_COMPILER.sha256). If your digest differs, review your compiler build before claiming reproduction. Installing CPU PyTorch adds optional gradient comparisons. Installing [cryptography](boros_run/requirements.txt) adds signed run tests. The benchmark audit uses only Python's standard library.

</details>

**Try breaking the proof.** In [the SIMD loop](linalg/src/lanes.rt), replacing `acc = acc + p;` with `acc = acc + acc;` drops the new product. That code type-checks, but it violates the [ordered accumulation proof](linalg/proofs/Lanes.antt). The [negative tests](check/proof.py) do this in disposable copies.

### Start a separate Rattle project

Create a [standalone forecast example](docs/new-project.md) that depends on this checkout. It trains on two points, resumes from a checkpoint and proves a prediction of **4.84375** for a new input. Change that expectation to 5 and the proof fails.

```sh
sh scripts/new-project.sh "$RATTLE" ../forecast
(cd ../forecast && sh verify.sh)
```

## Use your own data

For regression, put one or more target columns after the features in a headerless numeric CSV. Build the [portable runtime](docs/runtime.md#build-once), train on the example rows and check the result.

```sh
run=$(mktemp -d)
sh scripts/build-runtime.sh "$RATTLE" "$run/cpu"
b="$run/cpu/bin/boros"
head=$("$b" train examples/csv/train.csv --outputs 1 --seed 0 --lr .25 --epochs 4 --out "$run/line.bnet")
"$b" verify "$run/line.bnet" examples/csv/train.csv --expect "$head"
"$b" predict "$run/line.bnet" examples/csv/predict.csv
"$b" resume "$run/line.bnet" examples/csv/train.csv --out "$run/next.bnet"
```

This prints predictions of `2.8125` and `-0.9375` before the last update. Use `--classes N` for classification, with an integer label in the last column. See [input formats, examples and limits](docs/runtime.md#train-from-csv).

## Recognize handwritten digits

Use the [portable runtime](docs/runtime.md#build-once) to reproduce the [one-bit experiment](docs/one-bit.md). With the [pinned compiler](#run-the-proof) available, run

```sh
run=$(mktemp -d)
sh scripts/build-runtime.sh "$RATTLE" "$run/cpu"
"$run/cpu/bin/boros" digits --out "$run/digits"
```

Open `digits.html` in the new directory to draw a digit, inspect hidden units and browse all 65 mistakes offline. `evidence.json` records the checks and file digests. Add `--handoff` to repeat the experiment with [three local signing workers](examples/handoff/README.md) after installing [cryptography](boros_run/requirements.txt). Use `--archive /path/to/optdigits.zip` for an offline run.

The 64 → ReLU(64) → 10 classifier learned from 3,823 images and got **1,732 of 1,797 held-out digits right (96.38%)**. The command checks the [UCI Optdigits](https://doi.org/10.24432/C50P49) archive, trains for 40 epochs, resumes for 80 and replays **7,200 updates**. All 38,500 parameter bytes match uninterrupted training and the [experimental autodiff program](examples/classify/README.md). Rattle checks the training and inference programs. The [checked classifier](examples/classify_net/README.md) selects the winning label for each row and counts matches per batch. The host totals the counts and reports accuracy.

UCI Optdigits by E. Alpaydin and C. Kaynak (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Examples

| What you want to do | Start here | Verification |
| --- | --- | --- |
| Build tensors and train a Linear layer | [Typed workflow](examples/workflow/README.md) | Proof-enabled |
| Verify a claimed checkpoint by recomputation | [Replay](examples/replay/README.md) | Proof-enabled |
| Check an external training result | [Standard-input verifier](verify/README.md) | Proof-enabled verifier, experimental CSV helper |
| Hand a classifier to the next worker | [Three signed checkpoints](examples/handoff/README.md) | Trusted recipe and keys, checked numerical replay |
| Check signed jobs and resume on a second host | [Multi-party run](boros_run/README.md) | Proof-enabled worker and replay, Python orchestration |
| Backpropagate through Linear and ReLU layers | [Two-layer update](examples/pullback/README.md) | Proof-enabled |
| Resume SGD with momentum | [Optimizer state](examples/momentum_fit/README.md) | Proof-enabled |
| Train two output blocks concurrently | [Threads](examples/threads/README.md) | Proof-enabled |
| Locate checkpoint differences | [Replay and difference mask](examples/sequential_fit/diff_net/README.md) | Proof-enabled mask, host annotations |
| Select class labels and count matches | [CLS1 classifier](examples/classify_net/README.md) | Network output, first maximum and exact count per batch |
| Predict with a saved network | [PRD1 predictor](examples/sequential_fit/predict_net/README.md) | Proof-enabled scores on stdout |
| Shuffle each row exactly once per epoch | [Checked shuffle](examples/permutation/README.md) | Exact swaps and permutation proof |
| Send the data once and train by index | [Indexed trainer](examples/indexed_fit/README.md) · [20-round comparison](benchmark/indexed/README.md) | Checks the exact order of rows and updates |
| Train a network from bytes on stdin | [FIT1 trainer](examples/sequential_fit/train_net/src/main.rt) | Proof-enabled input, computation and output |
| Verify an indexed training claim | [Indexed replay](examples/indexed_verify_net/README.md) · [Measured comparison](benchmark/replay/README.md) | 7,200 updates in one checked request |
| Train and replay dense networks | [Ordered mini-batches](examples/sequential_fit/README.md) | Proof-enabled training and replay |
| Check scalar and SIMD arithmetic | [Products](examples/products/README.md) | Proof-enabled |
| Inspect update rules, rejection and checkpoint bytes | [Regression](examples/regression/README.md) | Proof-enabled |
| Read and write local models | [CLI](examples/csv/README.md) · [File API](examples/linear/README.md) | Experimental |
| Differentiate a graph with branches and shared weights | [Reverse mode and optimizer packets](examples/graph/README.md) | Proof-enabled |
| Try the original Rattle autodiff demo | [Autodiff example](examples/autodiff/README.md) | Experimental |
| Train, save and evaluate a neural network | [Digit classifier](examples/classify/README.md) | Experimental |

The [`boros` API](boros/src/lib.rt) and [`backward` functions](backward/src/lib.rt) are proof-enabled. The [`nn` API](nn/src/lib.rt), its original autodiff tape, extra layers, ordinary-file I/O in the CSV example and cross-framework benchmark use `--unproved`. Only use trusted inputs and ordinary files with those executables. See [proof scope and assumptions](docs/verification.md).

## How fast is it?

In an optimized build with proofs disabled, Boros took **15.13 µs** for the small 20-step Linear fit below on one CPU thread. PyTorch led the 64 × 64 matrix product at **9.78 µs**. These workloads include different amounts of framework and language overhead.

![Median times in microseconds for Boros, Candle, NumPy and PyTorch respectively. The fit took 15.13, 65.97, 153.83 and 307.16. Matrix multiplication took 15.20, 10.07, 11.86 and 9.78.](assets/comparison.png)

The following experiments separate framework overhead, threading and the cost of training a complete neural network.

| Question | Result on the same CPU |
| --- | --- |
| [How fast is one full MNIST epoch?](benchmark/mnist/README.md) | With data prepared, Boros took **516 ms**, explicit PyTorch **519 ms**, PyTorch autograd **578 ms** and Candle **1,278 ms**. Including Boros data preparation took **593 ms**. All 101,770 parameters agreed within 5.56 × 10⁻¹⁶. |
| [What if PyTorch runs the loop in C++?](benchmark/compiled/README.md) | For 20 explicit SGD updates at 32 × 16 × 8, Boros took **15.15 µs** against **53.16 µs** for C++ ATen with buffer reuse. C++ ATen won the 64 × 64 product, **9.12 µs** to **15.21 µs**. |
| [When does a second core help?](benchmark/threads/README.md) | The proof-enabled Boros driver measured **362.47 µs** for 20 updates at 64 × 64 × 64 against **692.51 µs** serial. At 32 × 16 × 8, serial won the short fit. |
| [Can we replay the same updates with less data?](benchmark/replay/README.md) | Replay input fell from **272.37 MB** to **3.33 MB**. Median verification time fell from **1,128 ms** to **618 ms** in 12 paired runs. |
| [Which digit trainer is fastest with identical shuffling?](benchmark/permutation/README.md) | Across 24 rounds, explicit PyTorch took **357 ms**, Boros with a checked shuffle and indexed trainer **551 ms** and PyTorch autograd **709 ms**. Boros achieved **1.29×** autograd throughput, below the 1.5× target. |
| [How long did the original digit trainer take?](benchmark/digits/README.md) | From CSV through 120 epochs to a saved model, explicit PyTorch took **479 ms**, the experimental Boros tape **541 ms**, PyTorch autograd **839 ms** and the proof-enabled Boros trainer **869 ms**. All four predicted the same 1,797 digits. |

The small cross-framework Linear fits above use explicit gradients and single-threaded binary64 arithmetic. The [benchmark report](benchmark/README.md) covers reverse-mode differentiation, a C control, both Boros build modes and the [raw samples](benchmark/results.json). The results do not establish general framework parity.

---

[Quick start](#run-the-proof) · [Verification evidence](docs/verification.md) · [Numerical limits](docs/api.md) · [License](LICENSE)
