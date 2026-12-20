# When every prediction stays the same

We changed one bit of a trained neural network and ran the entire test set again. **All 1,797 predicted digits stayed the same.** A replay of the original training accepted the saved model and rejected the edit.

[Read the measurements](../examples/sequential_fit/one_bit.json) · [Run the experiment](../examples/sequential_fit/one_bit.py) · [Inspect a forward pass](../examples/sequential_fit/trace.py)

| Check | Original | After changing one bit |
| --- | ---: | ---: |
| Last bias, binary64 | `0.13481516113649877` | `0.1348151611364988` |
| Low byte of that value | `10101010` | `10101011` |
| Correct on the test set | 1,732 / 1,797 | 1,732 / 1,797 |
| Test accuracy | 96.38% | 96.38% |
| [Training replay](../examples/sequential_fit/verify_net/src/main.rt) | Accepted, exit 0 | Rejected, exit 1 |

The last bias contributes to the score for digit 9. Flipping its lowest bit changed **1,644 of 17,970 raw scores**, all in that column. In the first test image, the score for 9 moved from `0.020417608479611174` to `0.0204176084796112`. The score for 0 stayed at `0.9824642208295573`, comfortably ahead. The predicted digit was still 0.

## What if the worker signs the edit?

In a [second experiment](../examples/handoff/README.md), three worker processes each trained for 40 epochs on the same machine. Each checked the previous signed checkpoint against the agreed training recipe. The final model matched uninterrupted training byte for byte. We then asked the last worker to sign a copy with the same one-bit edit and gave the auditor the correct new digest. The signature and digest checks passed. **Replaying the training rejected the result.** A signature establishes which key endorsed a claim. Replay checks the arithmetic of that claim.

## Which bit changed?

The initial verifier gave a yes or no answer. We then ran a [separate proof-checked diagnostic](../examples/sequential_fit/diff_net/README.md) with the training schedule and a single proposed checkpoint. It received no original final model or hint about the edit location. The original produced an all-zero mask. The edited checkpoint produced exactly one set bit, **bit 0 of byte 38,492**, in the second layer’s bias for digit 9. [Inspect the reports](../examples/sequential_fit/diff_net/result.json) or try a different edit.

## How a prediction works

The network takes 64 pixel counts from an 8 × 8 image, divides them by 16, and computes a weighted sum plus a bias for each of 64 hidden units. ReLU sets negative values to zero. A second Linear layer produces ten scores. The largest score wins, with ties going to the lowest index. These numbers are raw outputs trained with squared error. A score can exceed 1.

Here are six images from the official test file. Rows start at 1. We chose these examples to include a mistake. The accuracy above covers the full test set.

| Row | Active hidden units | Highest score | Prediction | Label |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 20 | 0.875441 | 7 | 7 |
| 4 | 25 | 0.856235 | 3 | 3 |
| 9 | 22 | 1.119631 | 8 | 8 |
| 6 | 27 | 0.499164 | **9** | **5** |
| 16 | 22 | 0.984362 | 5 | 5 |
| 1 | 22 | 0.982464 | 0 | 0 |

For image 6, the network assigned 5 a score of just `0.065990`. You can [browse the errors or draw your own digit](../examples/classify/README.md#explore-the-model-in-your-browser) offline.

## Reproduce the experiment

The shortest path uses the [portable runtime](runtime.md#build-once). In the kit directory, run

```sh
run=$(mktemp -d)
bin/boros digits --out "$run/digits"
```

This downloads and verifies the public dataset. Open `digits.html` in the output folder and inspect `evidence.json`. To locate the edit again from the same folder, run the following command. It prints a JSON report and exits 1 for a difference. A command error exits 2.

```sh
bin/boros diagnose "$run/digits/deliberately-wrong.bnet" "$run/digits/train.csv"
```

The default experiment recomputes the unsigned checksum after editing the parameter. To exercise signatures as well, install the [optional dependency](../boros_run/requirements.txt) and use `bin/boros digits --handoff --out "$run/signed-test"`. The worker keys are temporary. See [how each receipt is checked](../examples/handoff/README.md).

### Compare the independent training programs

Use Python 3.11+ and the [pinned Rattle toolchain](../README.md#run-the-proof) on x86-64 Linux with AVX2. From the repository root, build the three checked executables and train a reference model. Allow space for a temporary request of roughly 260 MiB.

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error \
  //examples/sequential_fit/train_net //examples/sequential_fit/verify_net \
  //examples/sequential_fit/predict_net
run=$(mktemp -d)
python3 -B examples/classify/demo.py "$RATTLE" "$run/digits"
python3 -B examples/sequential_fit/one_bit.py "$run/digits" \
  --classifier "$run/digits/classify" --out "$run/result.json"
cmp "$run/result.json" examples/sequential_fit/one_bit.json
```

If you already have the [UCI archive](https://doi.org/10.24432/C50P49), pass `--archive /path/to/digits.zip` to `demo.py`. It checks both the archive and the CSV contents. A successful `cmp` is silent. The record includes executable, input, parameter, score and label hashes. The script writes the changed model to a temporary directory and leaves your original intact.

To inspect all 64 hidden activations and ten scores for each image, keep `run` from above and export a trace.

```sh
python3 -B examples/sequential_fit/trace.py "$run/digits" --out "$run/trace.json"
python3 - "$run/trace.json" <<'PY'
import json, sys
with open(sys.argv[1]) as source:
    rows = json.load(source)["rows"]
for i in (8, 4, 9, 6, 16, 1):
    row = rows[i - 1]
    print(i, sum(x > 0 for x in row["hidden"]), format(max(row["scores"]), ".6f"),
          row["prediction"], row["target"])
PY
```

The trace exporter runs [the predictor](../examples/sequential_fit/predict_net/README.md) on the full network, then runs each layer separately with a host ReLU between them. The split pass reproduced all 17,970 full-pass binary64 scores byte for byte.

## What replay establishes

The [proof-enabled trainer](../examples/sequential_fit/README.md) repeats 7,200 ordered updates over 3,823 training images. It reproduces the 38,500 bytes encoding 4,810 weights and biases in two layer records. The experimental autodiff trainer supplies an independent implementation for comparison. The verifier gets the starting parameters, ordered batches, learning rates and proposed ending parameters. It recomputes the result and compares every byte. This costs another training pass.

Acceptance establishes consistency with those supplied inputs under the [Rattle assumptions](verification.md#trust-boundary). Several histories can produce the same result. A recipient must choose which inputs to trust and establish the origin and freshness of a claim separately. The Python recipe, display, dataset provenance and measured accuracy are outside the Rattle proofs.

**Dataset credit** — E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The exported trace groups pixel counts and labels with Boros activations and predictions.
