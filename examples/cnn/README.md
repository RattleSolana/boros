# Train a convolutional digit classifier

This example uses the [UCI Optdigits dataset](https://doi.org/10.24432/C50P49) by E. Alpaydin and C. Kaynak (1998), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We divide the pixel counts by 16 and reshape each example to one 8 × 8 channel. The [reader](../classify/demo.py) checks the archive and both official splits by SHA-256.

From the repository root, [build the CPU runtime](../../docs/runtime.md) once and run the example in a new directory.

```sh
python3 -B -m examples.cnn.train /tmp/boros-cnn
cmp /tmp/boros-cnn/full.safetensors /tmp/boros-cnn/resumed.safetensors
diff -u examples/cnn/evidence.json /tmp/boros-cnn/evidence.json
```

Pass `--archive /path/to/optdigits.zip` for an offline run. The example needs only the Python standard library and the pinned Boros executables.

## Architecture

```python
from boros import nn, optim

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
    nn.Flatten(), nn.Dropout(0.1), nn.Linear(16*4*4, 10),
)
optimizer = optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.005)
```

[The training loop](train.py) uses all 3,823 training images in each of 12 shuffled epochs, in batches of 64 including the last 47. It reduces the learning rate to 0.002 after epoch eight. There are 3,818 trainable parameters.

## Reproduce a restart

The first run writes a snapshot after update 377 and continues to 720. A fresh model and optimizer load that snapshot, including the random generator used for dropout. The loader reconstructs the next batch from the shuffle seed and saved cursor. No test image enters either training loop.

| Check | [Recorded result](evidence.json) |
| --- | ---: |
| Correct on the official test split | 1,748 / 1,797 (97.27%) |
| Remaining batch losses equal | 343 / 343 |
| Identical final snapshot bytes | 100,664 / 100,664 |
| Identical binary64 test scores | 17,970 / 17,970 |

The [graph executable](../graph/README.md) evaluates the requested matrix products, reductions, indexed reads, gradient accumulation and optimizer steps. Python chooses the image offsets, model definition, batches and random masks. The example compares two concrete executions. The [dense MNIST example](../mnist/README.md) separately verifies a complete recorded schedule.

For independent numerical comparisons use `python3 -B check/vision_torch.py` with CPU PyTorch. It checks grouped and dilated filters, padding, ties, pooling indices, normalization buffers, gradients and 12 AdamW updates. The official dataset is unnecessary for this test.
