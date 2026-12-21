# Train from indexed mini-batches

Send the dataset once. Each update identifies its rows in order and supplies its own binary64 learning rate. The [Rattle executable](src/main.rt) reads one `IDX1` request through EOF, applies [`sequential::step`](../../rattle/sequential/src/lib.rt) for each update, and writes the final layer records to standard output.

The 120-epoch [Optdigits recipe](../sequential_fit/digits.py) visits 3,823 rows per epoch over 7,200 updates. The same schedule and starting network fit in **3,291,248 bytes** with `IDX1`, down from 271,710,828 bytes with [`FIT1`](../sequential_fit/README.md). This is a reduction in input size. A single pass over a small dataset or a sparse selection from a large one can be cheaper with `FIT1`.

| Part | Bytes |
| --- | ---: |
| Header | 12 |
| Initial 64 → 64 → 10 layers | 38,500 |
| 3,823 rows × 74 binary64 values | 2,263,216 |
| 7,200 batch headers | 72,000 |
| 458,760 row indices | 917,520 |

## Run the checked target

Use the [pinned toolchain](../../README.md#run-the-proof) on x86-64 Linux with AVX2. From the Boros root, run

```sh
export RATTLE="${RATTLE:-../rattle}"
sh scripts/link-rattle.sh "$RATTLE"
bazel --max_idle_secs=180 build --jobs=1 --lockfile_mode=error //examples/indexed_fit
python3 -B examples/indexed_fit/check.py --limit
```

The [checker](check.py) requires the [pinned executable digest](verdict.sha256). It checks all output bytes against a scalar training loop, exercises duplicate and high-byte indices, and sends malformed inputs and failing file descriptors. `--limit` supplies 70,368,909 bytes without closing stdin to check early rejection at the input cap. For a direct comparison against the original packet format, add

```sh
bazel --max_idle_secs=180 build --jobs=1 --lockfile_mode=error //examples/sequential_fit/train_net
python3 -B examples/indexed_fit/check.py --fit1 bazel-bin/examples/sequential_fit/train_net/train_net
```

To reproduce the digit model, use the official `train.csv` and the 120-epoch `digits.bin` from [the classifier example](../classify/README.md).

```sh
run=$(mktemp -d)
python3 -B examples/indexed_fit/packet.py train.csv > "$run/train.idx"
./bazel-bin/examples/indexed_fit/indexed_fit < "$run/train.idx" > "$run/layers.bin"
python3 -B examples/indexed_fit/check.py --training train.csv --candidate digits.bin
```

The last command generates a fresh request and compares the entire result to the candidate following its 12-byte `BOROSDG1` header. The packet SHA-256 is `7ffded83b2c590b04e9296259fd7febbf87392845857b847f52b54f661876a66`.

## Build a request from Python

```python
import struct
import subprocess

from examples.indexed_fit.packet import encode

layer = struct.pack("<8sBBdd", b"BOROSLN1", 1, 1, 0.0, 0.0)
inputs = [[1.0], [-1.0]]
targets = [[3.0], [-1.0]]
schedule = [([1, 0, 1], 0.0625), ([0], 0.125)]
request = encode([layer], inputs, targets, schedule)
trained = subprocess.check_output(
    ["./bazel-bin/examples/indexed_fit/indexed_fit"], input=request
)
```

The [encoder](packet.py) accepts one `BOROSLN1` record per layer, two matching row iterables and a sequence of `(indices, rate)` updates. Index 1 appears twice in the first update above. Both occurrences contribute to the gradient in that order. The optimizer uses summed squared error and never divides the supplied rate by batch size.

## Wire format

All multi-byte fields are little-endian. There is no padding. Concatenate the following sections.

| Section | Python struct layout | Fields in order |
| --- | --- | --- |
| Header | `<4sBBHHBB` | `IDX1`, depth (1–64), zero, updates (1–8,192), rows (1–65,535), input width *k* (0–64), output width *n* (1–64) |
| Layers | One `BOROSLN1` per layer | Weights then bias, in forward layer order |
| Data | *k* + *n* consecutive `<d` fields per row | One full input row, then its matching target row |
| Updates | `<BBd`, then *m* consecutive `<H` fields | Batch size *m* (1–64), zero, rate, then *m* zero-based row indices |

The complete request is bounded by 70,368,908 bytes. A successful response contains only the concatenated trained `BOROSLN1` records. **Require exit status 0** before using any output. Status 1 means the request or a training transition was rejected. Status 2 signals an I/O failure. A failed write may have transferred a prefix.

## Verification boundary

The [decoder specification](indexed_packet/specs/Lib.antt) connects the layer and row bytes to the complete list of selected batches. Both fields of every dataset row must meet the ordinary tensor checks even when that row is never selected. The [proof](indexed_packet/proofs/Lib.antt) tracks the exact row order, validates each sequential update and establishes the same payload as a fully materialized `sequential::fit` on that schedule. Only the current batch and model are needed as the schedule advances.

The [I/O contract](specs/Lib.antt) connects a successful exit to the bytes read on descriptor 0 and written on descriptor 1. Output starts after EOF and the last index must end the request. The executable uses O3 with optimizer fallback disabled. Its proof covers the submitted bytes and model transition. It does not establish the origin of the dataset, verify an external sender or guarantee a runtime. The Python encoder and reference tests run outside the theorem.
