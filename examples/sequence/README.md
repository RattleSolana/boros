# Generate six digits with a causal Transformer

Given `198180`, the trained network generated `081891`. It received the six-digit prompt, a separator and its own previous answers. It had to predict the next digit six times. The leading zero counts.

| [Held-out result](evidence.json) | Initial weights | After 384 updates |
| --- | ---: | ---: |
| Complete answers correct | 0 / 512 | 512 / 512 |
| Individual digits correct | 320 / 3,072 | 3,072 / 3,072 |

This is a fixed-length synthetic task. The result measures generalization to new strings of six digits. It says nothing about longer inputs or natural language.

[Replay the Transformer updates](../graph_train/README.md) and find a one-bit weight edit that leaves every test answer unchanged.

## Reproduce the run

From the repository root, [build the pinned CPU executables](../../docs/runtime.md) and run the standard-library example. Use a new output directory.

```sh
python3 -B -m examples.sequence.reverse /tmp/boros-reverse
diff -u examples/sequence/evidence.json /tmp/boros-reverse/evidence.json
head /tmp/boros-reverse/generated.txt
```

To test generation independently, install CPU PyTorch and SafeTensors in an environment of your choice. [The second program](check_torch.py) reads the same checkpoint directly, builds a PyTorch encoder and compares every generated character. It does not import Boros. PyTorch 2.16.0+cpu reproduced all 3,072 digits in the recorded run.

```sh
python3 -B examples/sequence/check_torch.py /tmp/boros-reverse
```

## What the network learns

[The training program](reverse.py) samples 2,816 unique numbers without replacement, including numbers that start with zeros when formatted as six digits. The first 2,048 are for training, the next 256 for validation and the last 512 for testing. The optional `--validation` flag switches only the evaluation split.

```python
block = nn.TransformerEncoderLayer(
    32, 4, 64, dropout=0.05, batch_first=True, norm_first=True,
)
encoder = nn.TransformerEncoder(block, 2, norm=nn.LayerNorm(32))
```

Learned token and position embeddings feed two four-head layers. A linear projection scores the ten digits. There are 18,218 trainable parameters. During training the model sees earlier correct digits as context. A causal mask blocks future positions, and `ignore_index=-100` removes the prompt positions from cross-entropy. AdamW applies one update per 32 examples after global gradient clipping. The final model is saved and loaded into a fresh module before generation.

The [attention and batch operations](../graph/README.md) have checked Rattle implementations. The Python program chooses how to encode prompts, build the graph and apply the updates. The [structural tests](../../check/transformer.py) exercise prefix independence, zero gradient to future tokens, clipping and exact checkpoint continuation. The [PyTorch comparison](../../check/transformer_torch.py) checks attention weights, both encoder and decoder gradients, momentum updates, ignored labels and class weighting.
