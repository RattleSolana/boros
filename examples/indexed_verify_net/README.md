# Check an indexed training claim

An IVR1 request asks whether every byte of a proposed model agrees with the [indexed training schedule](../indexed_fit/README.md). The [executable](src/main.rt) first reads to EOF. It replays all updates and compares the complete result, including headers, biases and signed zeros. It writes nothing. Exit status 0 means a match, 1 a rejected request or result, and 2 an input error.

| Field | Encoding |
| --- | --- |
| Magic | Four ASCII bytes `IVR1` |
| Claim length | Little-endian 32-bit unsigned byte count, with the top byte zero |
| Claim | Exactly that many bytes of concatenated BOROSLN1 records |
| Schedule | One complete IDX1 request, including the starting weights, all rows, indices and rates |

The largest request has 72,499,476 bytes. The [success condition](specs/Lib.antt) binds the submitted prefix to the result of the complete IDX1 suffix. The indexed trainer and verifier share the checked packet interpreter and SGD implementation. This theorem covers acceptance of the supplied bytes. The recipient still chooses the trusted starting data and recipe.

## Using the SDK

```python
from boros import load

model = load("trained.bnet", expect=trusted_digest)
model.verify(x, y)
model.verify(x, y, expanded=True)
```

For eligible repeated passes, the first call reconstructs the indices independently in Python from the epoch numbers and seeds. The training encoder and its shuffle output are never reused. The second call sends the same rows as explicit batches through FIT1 and SEQ1. Both calls repeat the arithmetic. Diagnosis uses the expanded path and the DIF1 bit mask.

The SDK falls back to explicit batches if a single indexed request would be larger, contain more than 65,535 rows or exceed 8,192 updates. An indexed verification failure is final.

## Reproduce

```sh
sh scripts/build-runtime.sh "$RATTLE"
python3 -B examples/indexed_fit/check.py --limit \
  --fit1 bazel-bin/examples/sequential_fit/train_net/train_net \
  --verify bazel-bin/examples/indexed_verify_net/indexed_verify_net
python3 -B check/network.py
```

The tests compare the training result with scalar calculations and the expanded Rattle trainer. They cover repeated indices, upper bounds, incorrect shuffles, multiple phases, a short last batch, edited claims, malformed inputs and EOF. [Performance measurements](../../benchmark/replay/README.md) include all 7,200 Optdigits updates.
