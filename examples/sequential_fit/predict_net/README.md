# Run a checked prediction

`predict_net` loads the [trained layer payload](../README.md#save-reload-and-resume), evaluates the network on a batch of rows and writes raw binary64 scores. Its [contract](specs/Lib.antt) ties every output byte to the entire request read on stdin through EOF.

On the [handwriting example](../../classify/README.md), the executable matched an independent scalar calculation for **all 17,970 scores** across 1,797 held-out images. Choosing the largest score per image classified 1,732 correctly. The proof covers the score bytes. Accuracy is a measurement on that split.

## Try the three-layer model

After the [compiler setup](../../../README.md#run-the-proof), run these commands from the repository root on x86-64 Linux.

```sh
bazel build --jobs=1 --lockfile_mode=error //examples/sequential_fit/predict_net
predictor=./bazel-bin/examples/sequential_fit/predict_net/predict_net
cmp "$predictor" "$predictor.verdict"
printf '%s  %s\n' "$(cat examples/sequential_fit/predict_net/verdict.sha256)" "$predictor" | sha256sum -c -
test ! -e "$predictor.verdict.axioms"
```

Use three scalar Linear layers with weights 1, 2 and 3 and zero biases. ReLU follows the first two layers. Inputs `-1` and `1` give scores `0` and `6`.

```sh
python3 - "$predictor" <<'PY'
import struct
import subprocess
import sys

def layer(weight):
    return struct.pack("<8sBBdd", b"BOROSLN1", 1, 1, weight, 0.0)

header = struct.pack("<4s4B", b"PRD1", 3, 2, 1, 0)
inputs = struct.pack("<2d", -1.0, 1.0)
layers = layer(1.0) + layer(2.0) + layer(3.0)
result = subprocess.check_output([sys.argv[1]], input=header + inputs + layers, timeout=30)
print(struct.unpack("<2d", result))
PY
```

For a checkpoint produced by `train_net`, supply its entire stdout as `layers`. Use the depth and input width from the training request.

## PRD1 format

All matrices use row-major, little-endian binary64 values. Let `m` be the number of rows, `k` the input width and `n` the final layer's output width.

| Field | Bytes |
| --- | --- |
| Magic | ASCII `PRD1` |
| Dimensions | Four unsigned bytes for depth, `m`, `k`, then zero |
| Input | Exactly `m × k × 8` bytes |
| Parameters | One complete [BOROSLN1](../../../docs/api.md#checkpoints) record per layer, in forward order, followed by EOF |

Depth ranges from 1 through 64. Both `m` and `k` range from 0 through 64. Adjacent shapes must match and output widths range from 1 through 64. The maximum request size is 2,163,336 bytes. The [network's numerical limits](../README.md#train-with-your-own-batches) apply throughout.

Accept only normal exit 0. On success stdout has exactly `m × n × 8` bytes, with no header. Zero rows give an empty response. Invalid requests exit 1. An I/O error can exit 2. Discard partial output on failure and set a deadline for input streams that might stay open.

The [I/O proof](proofs/Lib.antt) covers the bytes seen by the executable, including short reads and writes. The caller selects trusted features and parameters and interprets the resulting scores.

## Check the scores

```sh
python3 -B check/predict_net.py "$predictor"
python3 -B check/predict_net.py "$predictor" --digits "$run/digits"
```

The first command runs offline tests. The second adds the handwriting demo output from [training and replay](../README.md#reproduce-the-handwriting-model).
