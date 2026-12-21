# Training a CNN and a small causal Transformer

This compares public CPU training paths on the [Optdigits CNN](../../examples/cnn/train.py) and [digit reversal Transformer](../../examples/sequence/reverse.py). Each sample starts from identical parameters and empty AdamW state. It performs **eight different consecutive minibatch updates** from the start of the example's first shuffled epoch. The next shuffled batch supplies a post-training logit check. No example or minibatch is selected by performance.

| Workload | Training data per sample | Model | AdamW |
| --- | --- | --- | --- |
| CNN | 8 × 64 grayscale 8 × 8 images from the official training split | Two convolutions, ReLU, max pooling and a classifier, 3,818 parameters | lr 0.008, betas (0.9, 0.999), decay 0.005 |
| Reversal | 8 × 32 sequences of 12 tokens, six scored digits each | Two pre-norm encoder layers, four causal heads, width 32, feed-forward width 64, 18,218 parameters | lr 0.004, betas (0.9, 0.98), decay 0.01, global L2 gradient clipping at 1 |

Both use binary64, mean cross-entropy, AdamW epsilon 10⁻⁸ and decay on every parameter. The sequence loss ignores the six prompt positions with target −100. **All dropout probabilities are zero**, including attention dropout. Training mode stays on. Different framework random generators would otherwise supply different masks. Each case uses the example's initialization and shuffle seeds. PyTorch receives the Boros parameters by name and the same batch values, with integer class labels and token IDs. The CNN uses [UCI Optdigits](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with pixels divided by 16.

## Results

Median milliseconds per minibatch across 12 rounds on one CPU thread. Each round times eight updates together. The [record](results.json) includes every sample from [Boros 0.2.0a19](https://github.com/RattleSolana/boros/tree/009f2fc) and PyTorch 2.16.0+cpu with MKL on an Intel Core i5-14400.

| Model | Boros step | Boros run | PyTorch AdamW | PyTorch fused AdamW |
| --- | ---: | ---: | ---: | ---: |
| Optdigits CNN | 1.922 | 1.835 | 1.139 | **1.105** |
| Causal Transformer | 14.441 | 12.414 | 3.508 | **3.226** |

PyTorch with fused AdamW delivered 1.66× the throughput of Boros run on the CNN and 3.85× on the Transformer. Both Boros paths returned the same losses, weights, moments and probe logits byte for byte. The largest PyTorch difference was under 7.86 × 10⁻¹⁵ for the CNN and 9.45 × 10⁻¹³ for the Transformer.

## Timing scope

The stopwatch covers the complete training window from resident minibatches to updated parameters, optimizer state and eight scalar losses. It excludes imports, loading, shuffling, batch preparation, model and optimizer construction, worker startup, inspection, evaluation and replay. The first optimizer step includes allocating AdamW state.

- `boros_step` runs the public forward, loss, backward, optional clipping and step loop inside a warm `b.session()`.
- `boros_run` builds eight loss graphs inside the timer and submits them through one `optimizer.run` in the same warm session. It includes encoding and exchanging the training request, committing the returned state and reading the losses. It creates a replayable trace.
- `torch` and `torch_fused` run the same public step loop with PyTorch CPU autograd and default or explicitly fused AdamW. Both use the built-in Transformer encoder with a precomputed causal mask and position indices.

An untimed pass checks every pre-update loss, every final parameter, both AdamW moment tensors and every next-batch logit. The individual-step paths also compare logits and any pre-clipping gradient norm before each update, then all parameters and moments after it. Maximum absolute error against `boros_step` must be below 10⁻¹⁰. Both Boros paths must agree byte for byte. The standalone verifier replays the distinct training request outside the session and detects a one-bit edit in a final second moment. A second untimed pass warms the regular loops with intermediate inspection disabled. Every warm-up and timed output must match its own reference bytes. Every timed trace must match the verified request and response.

Each four-round block balances method position and immediate predecessor. The report shows the median whole-window time divided by eight and the corresponding examples per second. It measures short, fixed-shape training windows. It cannot establish full-epoch performance, training accuracy or speed on other sizes and hardware.

## Reproduce

Use the x86-64 Linux Boros CPU runtime, NumPy, and a CPU PyTorch build supporting fused AdamW in binary64. Supply a local [Optdigits ZIP](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip). The example reader checks the archive and split hashes. From the repository root, choose an available logical CPU and unused output paths.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B benchmark/models/measure.py --cpu 0 --archive optdigits.zip \
    --check-only --out checked.json
python3 -B benchmark/models/measure.py --cpu 0 --archive optdigits.zip \
    --blocks 3 --out models.json
python3 -B -S benchmark/models/audit.py models.json --archive optdigits.zip
```

With `--check-only` there are no timing samples. The [audit](audit.py) uses Python's standard library and local source files. It rebuilds the initial parameters and shuffled input hashes, checks the executable pins, declared numerical comparisons, replay summary, metadata and timing order, and recomputes the medians. Supply `--sha256` with the separately retained digest printed by the original run to detect edits to any sample. When a separately trusted report digest is supplied, it pins the original source and program hashes. The audit checks the local measurement code and can use the pinned CNN batch digest if the archive is unavailable. The report contains hashes instead of model tensors and training traces. Rerun the driver to verify the underlying computation or measure another machine.
