# Verified dense networks

Train a stack of up to 64 affine layers, with ReLU after each hidden layer. Inputs, outputs and batches can each be up to 4,096 wide. All four Linux programs read one request to EOF. Only trust stdout after exit code 0. Exit code 1 means rejection and 2 means an I/O failure. The input limit is 512 MiB including all framing.

| Program | Request | Result on success |
| --- | --- | --- |
| [dense_net](src/main.rt) | DTR2 | Every updated weight, bias and optimizer slot in forward order |
| [dense_verify](../dense_verify/src/main.rt) | DVR2 | Empty output. All claimed bytes match replay |
| [dense_diff](../dense_diff/src/main.rt) | DIF2 | One XOR byte per claimed byte. An all-zero mask means equality |
| [dense_predict](../dense_predict/src/main.rt) | DPR2 | Scores, probabilities, log probabilities, or labels and a correct count |

Build and test the programs from the project root with the [pinned compiler](../../README.md#run-the-proof).

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel --ignore_all_rc_files build --jobs=1 --lockfile_mode=error \
    //examples/dense_net //examples/dense_verify //examples/dense_predict //examples/dense_diff
python3 -B check/wide.py
```

## One update by hand

Take a layer with weight 1 and bias 0. Its input is one white pixel and its target is 3. After division by 255 the input is 1. The prediction is 1 and both summed squared-error gradients are −4. The momentum buffers start at zero. With learning rate 0.125 the new weight is 1.5, the new bias is 0.5 and both buffers hold −4.

```python
import struct
import subprocess

request = struct.pack("<4s4B4H", b"DTR2", 1, 1, 0, 1, 1, 1, 1, 1)
request += struct.pack("<HH4d", 1, 1, 1, 0, 0, 0)
request += struct.pack("<Bd", 255, 3)
request += struct.pack("<H8dH", 1, 0.125, 1, 0.9, 0, 1e-8, 0, 1, 1, 0)
state = subprocess.check_output(["bazel-bin/examples/dense_net/dense_net"], input=request)
assert struct.unpack("<4d", state) == (1.5, -4.0, 0.5, -4.0)
claim = struct.pack("<4sI", b"DVR2", len(state)) + state + request
subprocess.run(["bazel-bin/examples/dense_verify/dense_verify"], input=claim, check=True)
```

## Wire format

All fields are little-endian. Format strings use Python's `struct` notation. A parameter is a row-major array of binary64 values followed by zero, one or two arrays of exactly the same shape. The extra arrays hold momentum velocity or Adam first and second moments. A layer contains two u16 dimensions `k,n`, the k×n weight parameter and the 1×n bias parameter. The response omits the dimensions, which the request fixes.

### Training

| DTR2 section | Format | Contents |
| --- | --- | --- |
| Header | `<4s4B4H` | DTR2, depth, slots, categorical flag, packed flag, input width, output width, update count, dataset rows |
| Layers | depth records | Forward order, with slots as specified above |
| Dataset | one record per row | All features, then one binary64 target per output. Packed features are unsigned bytes divided by 255 in Rattle. Other features are binary64 |
| Updates | one record per update | `<H8d` for batch size, rate, gradient multiplier, β₁, β₂, ε, weight decay and two bias-correction divisors, then one u16 row index per observation |

The runtime indexes the original byte table and expands only the selected minibatch. It checks floating-point inputs and targets even in unselected rows. For packed images, a checked 256-entry table gives the same result as binary64 division by 255 for each byte. The [selection contract](wide_packet/specs/Lib.antt) binds every selected slice and its order to the original bytes.

Both counts are between 1 and 65,535. Each update can reuse or repeat rows. The full dataset and all update records must be consumed. DVR2 and DIF2 prefix the entire DTR2 request with `<4sI` containing the magic and length of the claim, followed by the claim itself.

### Inference

DPR2 begins with `<4s4BHH` for magic, depth, slots, method, packed flag, input width and batch size. Method 4 adds one u16 reference per observation immediately after this header. Layers follow, then the feature matrix. Inference uses only parameter values, so callers can omit all slots and set the slot count to zero.

Methods 0, 1 and 2 return row-major binary64 scores, softmax and log-softmax. Methods 3 and 4 return a u16 label per row with the first maximum winning ties, followed by a u16 count. This count is zero without references.

## What is checked

The [packet specification](wide_packet/specs/Lib.antt) binds the inputs, ordered indices, optimizer coefficients and returned bytes. [Backpropagation](../../rattle/dense/specs/Lib.antt) uses the pre-update weights throughout. [Normalization](../../rattle/objective/specs/Lib.antt) subtracts the row maximum and uses Rattle's models of binary64 exp and log. [Optimizer steps](../../rattle/optim/specs/Lib.antt) fix the order of operations for SGD, momentum and bias-corrected Adam with decoupled weight decay. Zero decay gives Adam.

These contracts describe successful computations. They allow rejection on unsupported shapes, numerical values and intermediates. They establish the stated floating-point recurrences. Accuracy, convergence, authenticity and selection of the intended data and hyperparameters need separate evidence.

The caller supplies the target rows and the schedule, including reduction scales and bias corrections. For cross-entropy the caller must supply unit-mass targets for the gradient `softmax(scores) - target` to have the usual interpretation. The Python classifier builds one-hot targets from integer labels. When checking another party's work, independently reconstruct the intended schedule. Replaying a worker's self-selected request alone cannot establish what work was assigned.
