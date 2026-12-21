<p align="center">
  <img src="docs/assets/boros.jpg" width="112" height="112" alt="Boros, a pixel-art ouroboros on terracotta">
</p>

<h1 align="center">Boros</h1>

<p align="center"><strong>A machine learning framework in Rattle with a formally verified CPU core.</strong></p>

<p align="center">
  <a href="docs/build.md">Build</a> ·
  <a href="docs/runtime.md">Python and CLI</a> ·
  <a href="docs/walkthrough.md">Rattle</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="docs/verification.md">Proofs</a> ·
  <a href="benchmark/overview.md">Benchmarks</a> ·
  <a href="docs/comparison.md">Compare frameworks</a>
</p>

Train a model, pass the checkpoint to another machine and replay the updates to check every byte. Boros uses Rattle for the numerical work and Python for building models, preparing data and running experiments.

**CPU alpha** · Rattle on x86-64 Linux with AVX2 · binary64 · [Apache-2.0](LICENSE)

## Try it

Give your coding agent one request.

> Use the [Boros skill](.agents/skills/boros/SKILL.md) from https://github.com/RattleSolana/boros to make me a neural network. Show me a prediction and check how well it learned.

[Install the skill](docs/starter.md#use-your-agent) or [build an offline skill ZIP](docs/starter.md#agents-that-accept-a-skill-zip). Start with the example or a local CSV. You keep the code, model and runner.

Prefer a command? From this checkout with Python 3.11+, run

```sh
python3 -B -m boros project demo --out my-network
```

The demo needs no dataset or Python packages. It learns to recognize points inside a circle. It got **190 of 200** unseen points right. Always choosing the most common training label got 88. [Use your own CSV](docs/starter.md#bring-a-csv) to predict categories or numbers.

Without a native runtime the starter uses portable Python. A Python replay checks consistency. To require the proof-enabled programs, use `--engine rattle` with the setup below.

### Set up Rattle

With the [pinned Rattle compiler](docs/build.md) and Python 3.11+ installed, build the verified executables and package them with the Python interface. A second machine can use an [offline wheel](docs/runtime.md#install-an-offline-wheel) without the compiler.

```sh
sh scripts/build-runtime.sh "$RATTLE"
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --no-deps .
.venv/bin/boros doctor
```

Train a two-layer network on XOR and verify the result by recomputing the training steps.

```python
from boros import Sequential

x = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 1, 1, 0]
model = Sequential(2, 8, 2, classifier=True).fit(x, y, epochs=200, lr=0.1)
assert model.verify(x, y)
print(model.predict(x))  # [0, 1, 1, 0]
```

For custom models, use [`boros.nn` and autograd](docs/autograd.md). Try a [spiral classifier](examples/graph/spirals.py) with shared weights or [predict the next character category with a GRU](docs/recurrent.md). You can [exchange weights with PyTorch and Candle](docs/weights.md) through SafeTensors.

## Reproduce a result

**[Can you catch a one-bit edit?](examples/graph_train/README.md)** We changed the sign of one Transformer weight. All 3,072 generated digits stayed the same. Replaying the final eight updates located bit 63 of `head.weight[0,0]` from the training request and the edited result alone.

| Model | Held-out result | Independent check |
| --- | --- | --- |
| [MNIST](examples/mnist/README.md) | 9,800 of 10,000 images | Replay found [one flipped momentum bit](examples/mnist/evidence.json) even though all 100,000 scores stayed identical. |
| [Row-by-row GRU](examples/mnist/README.md#read-a-digit-one-row-at-a-time) | 9,067 of 10,000 digits with half the image, 9,633 with all rows | PyTorch matched all 40,000 predictions across four cutoffs. Reloading at step 469 reproduced the final checkpoint exactly. |
| [Convolutional classifier](examples/cnn/README.md) | 1,748 of 1,797 Optdigits images | Restarting mid-epoch reproduced 343 losses and the full checkpoint byte for byte. |
| [Causal Transformer](examples/sequence/README.md) | 512 of 512 six-digit reversals | [PyTorch](examples/sequence/check_torch.py) loaded the same weights and generated all 3,072 digits identically. |

On one CPU thread, a [prepared MNIST epoch](benchmark/mnist/README.md) took **342 ms** in Boros, **519 ms** in explicit PyTorch, **577 ms** in PyTorch autograd and **1,279 ms** in Candle. Including Boros data preparation took **392 ms**. This workload benefits from many zero pixels. PyTorch won on [fully dense inputs](benchmark/density/README.md). Boros led on a [small fixed-batch regression network](benchmark/mlp/README.md). PyTorch led on [CNN and Transformer training](benchmark/models/README.md).

## Run the proof

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/workflow
./bazel-bin/examples/workflow/workflow && echo 'Verified training and reload passed'
```

The [Rattle example](examples/workflow/src/main.rt) trains a linear model, saves its parameters and proves the result after another step. See the [build guide](docs/build.md) to reproduce the release checks or [start a separate project](docs/new-project.md).

The [proofs](docs/verification.md) specify supported binary64 computations and their input and output bytes. Replay checks a claim against the supplied inputs. It still takes trusted data, a known starting state and a pinned executable to establish what run you checked. Use [`optimizer.run`](docs/autograd.md#replay-custom-training) to keep forward, backward and optimizer updates together in Rattle.

[Boros source](rattle/README.md) · [Python API](docs/autograd.md) · [Rattle API](docs/api.md) · [Train from CSV or draw a digit](docs/demos.md) · [Signed handoff](examples/handoff/README.md)
