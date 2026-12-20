# A verified shuffle for mini-batch training

The same row order matters for training, resuming and checking someone else's answer. A 12-byte request describes a sequence of epochs. The [Rattle program](src/main.rt) emits every row index for the first epoch, then the second, and so on. A successful run certifies the specified sequence of swaps and that **each row occurs exactly once per epoch**.

## Try it

From the Boros checkout with the [pinned Rattle compiler](../../README.md#run-the-proof), run

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/permutation
python3 -B examples/permutation/check.py
```

This Python example requests two epochs of five rows each.

```python
import struct
import subprocess

query = struct.pack("<4sHHI", b"PRM1", 5, 2, 1709)
reply = subprocess.check_output(["bazel-bin/examples/permutation/permutation"], input=query)
assert list(struct.iter_unpack("<5H", reply)) == [(1, 0, 2, 3, 4), (2, 4, 3, 1, 0)]
```

For the next two epochs, use seed 1711. To resume after any number of complete epochs, add that count to the original seed.

## Format and guarantees

The header is ASCII `PRM1`, then little-endian `u16` rows, `u16` epochs and `u32` first seed. Send exactly one header, then EOF. Rows range from 1 to 65,535 and epochs from 1 to 8,192. The product is at most 1,048,576. The seed must be positive and the seed plus the number of epochs must be at most 2,147,483,647.

Each epoch starts with zero-based indices in increasing order and state equal to the first seed plus the zero-based epoch number. For each remaining width from the number of rows down to 2, set `state = (48271 * state) % 2147483647` and swap positions `width - 1` and `state % width`. The result is deterministic. The contract makes no claim of statistical uniformity or unpredictability.

The [library contract](epoch_order/specs/Lib.antt) requires every valid packet to succeed and every accepted result to match the schedule and permutation property. The [executable contract](specs/Lib.antt) connects normal exit 0 with EOF on stdin and the complete sequence of little-endian `u16` indices on stdout. Exit 1 rejects the request and 2 indicates I/O failure. Discard all output on failure.

The [test](check.py) compares 11 schedules with independent row generation, checks continuation and exercises 27 malformed requests and I/O failures. For the Optdigits recipe, 3,823 rows over 120 epochs yield 917,520 bytes with SHA-256 `7f1d7b736d90469d6a01c5ade56330c8ef5d96789891c3dbb3bcffcc7e49adca`.

The [Python interface](../../docs/runtime.md) groups the output into batches for the [indexed trainer](../indexed_fit/README.md). These two programs have separate proofs. The host chooses the seeds, constructs the batches and passes bytes between the processes.
