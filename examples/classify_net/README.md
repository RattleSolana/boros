# Checked classification from model bytes

A neural network outputs scores. The winner and the number of correct predictions depend on another calculation. The `classify_net` executable checks the complete path from a network and feature matrix to the selected classes and optional number of matches in a batch.

## Try a batch

From the repository root with the [pinned compiler](../../README.md#run-the-proof), run

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/classify_net
python3 -B check/classify_net.py bazel-bin/examples/classify_net/classify_net
```

This classifier returns scores `[x, -x]`. The first two examples are clear wins. At zero the columns tie, so the first one wins.

```python
import struct
import subprocess

labels = bytes([0, 1, 1])
features = struct.pack("<3d", 2.0, -2.0, 0.0)
layer = struct.pack("<8sBB4d", b"BOROSLN1", 1, 2, 1.0, -1.0, 0.0, 0.0)
header = struct.pack("<4s4B", b"CLS1", 1, 3, 1, 3)
packet = header + labels + features + layer
out = subprocess.check_output(["bazel-bin/examples/classify_net/classify_net"], input=packet)
assert list(out) == [0, 1, 0, 2]  # three predictions followed by two matches
```

Use [`boros assess`](../../docs/runtime.md#check-class-labels) for a CSV and a saved model. For the held-out [digit example](../../docs/demos.md#recognize-handwritten-digits), the [independent test](../../check/classify_net.py) checks 29 batches in both modes for the original and edited models. All 1,797 labels agree and both models get 1,732 correct. The [one-bit experiment](../../docs/one-bit.md) shows why equal labels alone cannot establish equal parameters.

## CLS1 format

Send one request to stdin and close the stream. There is no padding.

| Field | Encoding |
| --- | --- |
| Header | `CLS1` followed by four single bytes for layer count, row count *m*, input width *k* and reference count *q* |
| References | Zero bytes for prediction, or *m* raw one-byte labels for scoring |
| Features | *m × k* little-endian binary64 values in row-major order, already scaled |
| Parameters | One [BOROSLN1](../../docs/api.md) record per layer in forward order |

Depth, *m* and *k* each range from 1 through 64. The final width *n* is 2 through 64. A reference must be in the half-open range `[0, n)`. Reference bytes are class indices, so digit 9 is one byte of value 9. Request length is at most 2,163,400 bytes.

On exit 0, stdout holds exactly *m* label bytes and, if *q = m*, one additional byte giving the number correct. Exit 1 rejects a request. Exit 2 indicates I/O failure. Ignore all output on any failure.

## What is checked

The [library](../../rattle/classification/src/lib.rt) uses the [IEEE comparison recurrence](../../rattle/classification/specs/Lib.antt). Column zero is the initial winner. From left to right a strictly greater score replaces it. Equal scores keep the earlier index, including a tie between positive and negative zero. The proof checks the exact recurrence, output length and label bounds. The count routine accepts all in-range references under its shape contract. Each returned count equals the number of pairwise matches.

The [program contract](specs/Lib.antt) ties the selected indices to the specified dense forward pass on the bytes read through EOF, and to the complete bytes written to stdout on success. The [negative controls](../../check/proof.py) change the tie rule, count errors as successes, print a false zero and redirect output.

The host chooses images, labels, scaling, batch boundaries and the model. It sums the checked counts across batches and divides by the total to report accuracy. A verified count says nothing about test-set quality, independence or future performance.
