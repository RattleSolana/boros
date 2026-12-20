# Recognize handwritten digits

Train a two-layer neural network in Rattle, reload its parameters in a new process and classify images from writers the model has never seen. The [model](src/model.rt) uses Boros reverse-mode autodiff for every update.

**96.38% held-out accuracy** on the official UCI Optdigits split, with 1,732 of 1,797 images classified correctly. The training and evaluation CLI runs with `--unproved`. [The standalone trainer and verifier](../sequential_fit/README.md#reproduce-the-handwriting-model) can reproduce and check the same parameters over the entire 7,200-update schedule. Their proofs concern the bytes read and the resulting parameters. They do not establish test accuracy.

## Train with the checked runtime

From the source tree with the [pinned compiler](../../README.md#run-the-proof), run

```sh
run=$(mktemp -d)
sh scripts/build-runtime.sh "$RATTLE" "$run/cpu"
"$run/cpu/bin/boros" digits --out "$run/digits"
```

The [checked recipe](checked.py) resumes from epoch 40, replays training, rejects a deliberately altered checkpoint and exports a standalone `digits.html` viewer. See the [runtime guide](../../docs/runtime.md#reproduce-the-digit-experiment) for offline and signed runs. The separate experimental implementation below uses a dynamic tape and provides a second reference model.

## Run the demo

From the repository root on x86-64 Linux with AVX2, set `RATTLE` to the [pinned Rattle checkout](../../README.md#run-the-proof). Use Python 3.11 or newer with just the standard library.

```sh
run=$(mktemp -d)
python3 -B examples/classify/demo.py "$RATTLE" "$run/digits"
```

The script downloads the [UCI archive](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip), verifies SHA-256 digests for the archive and both CSVs, builds `classify`, runs training and evaluation, then shows the first four test images in your terminal. Pass `--archive /path/to/optdigits.zip` to use a local copy. The output directory must be new.

```text
epochs 120
examples 3823
updates 7200
Held out    1732/1797 (96.38%)
```

The result uses a fixed recipe. To select the epoch count, we trained on the first 3,200 training rows and compared 1, 5, 20, 60 and 120 epochs on the remaining 623 training rows. The 120-epoch model had the highest validation accuracy (612/623). We then restarted from the same initialization, trained on all 3,823 training images and evaluated on the separate official test set.

## Explore the model in your browser

Open [viewer.html](viewer.html) from your local checkout, choose **Open model** and select the generated `digits.bin`. The single HTML file needs no server, packages or network connection. If training runs on another machine, copy the checkpoint to the computer with your browser.

Draw on the 8 × 8 grid or use **Open CSV** to load `test.csv`. The viewer reports accuracy across the original rows. **Next error** jumps to a misclassified image. Edit it to see how the predicted digit, hidden activations and ten class scores change. **Reset** restores the row. **Save CSV** exports the current pixels for `classify predict`.

With the grid focused, arrow keys move between pixels, Space paints, Delete erases and the plus and minus keys change a pixel by one. The viewer runs an independent JavaScript forward pass in binary64. It checks checkpoint structure, dimensions and parameter bounds. It cannot authenticate a checkpoint and has no formal proof.

### Share one offline file

Create a standalone version that opens with the trained model and all 1,797 held-out images loaded.

```sh
python3 -B examples/classify/export.py "$run/digits" "$run/boros-digits.html"
```

Open the resulting HTML file directly. It embeds the two checked files and the UCI attribution. The exporter accepts only the published 120-epoch model and the original test split, checked by size and SHA-256. Choose a new output filename. For other models, open the original viewer and use the file picker.

## Resume and predict

The executable is self-contained. In the demo directory, compare a 40 + 80 epoch run with the original 120-epoch checkpoint.

```sh
(
  cd "$run/digits"
  ./classify train train.csv 40 part.bin
  ./classify resume part.bin train.csv 80 continued.bin
  cmp continued.bin digits.bin
  ./classify evaluate continued.bin test.csv
  ./classify predict continued.bin pixels.csv
)
```

The four predictions are `0`, `1`, `2` and `3`. To use your own data, supply unquoted headerless CSV files up to 1 MiB. Each row contains 64 integer pixel counts from 0 through 16 in row-major order. For training and evaluation, append the digit label from 0 through 9. For prediction, omit it. Scores are unnormalized, with ties going to the lowest digit.

## How the model works

- Each 8 × 8 image becomes 64 binary64 features by dividing the pixel counts by 16. The network has 64 hidden units with ReLU and ten output scores.
- The [training step](src/model.rt) builds a fresh `nn::Tape` with four trainable tensors. It differentiates the summed squared error against one-hot labels and applies SGD at `0.0625 / batch_rows`. Each epoch has 59 batches of 64 images and one batch of 47.
- A fixed seed initializes the weights. Each epoch uses its own deterministic permutation. Continuing on identical data in the same row order with the same executable reproduces the parameter bits. You can train up to 1,000 epochs in total.
- The 38,512-byte `BOROSDG1` file contains the completed epoch count as a little-endian 32-bit integer and two [BOROSLN1](../../docs/api.md#checkpoints) layers. This format records no dataset identity or training history and has no authentication. Use trusted ordinary files. Saving requires a new filename and a failed write may leave a partial file.

## Check the results

Run the [independent checks](../../check/classify.py) against the actual CLI and the full demo output.

```sh
python3 -B check/classify.py "$run/digits/classify" --demo "$run/digits"
```

Python decodes the saved parameters and checks every held-out prediction, the epoch count, the model digest and byte-for-byte continuation. The checkpoint SHA-256 from this run is `106a4b1d3334ce559b1f8cb2345d3bcae81428569ce0af3e7f8bac6222c690d5`.

For an offline test without downloading a dataset, build the executable and omit `--demo`. The test calculates both layer gradients by hand for a synthetic dataset, checks every parameter bit after a full batch and a short final batch, and exercises prediction, resume and malformed inputs.

```sh
scratch=$(mktemp -d)
sh examples/classify/build.sh "$RATTLE" "$scratch/classify"
python3 -B check/classify.py "$scratch/classify"
```

The optional [browser check](../../check/classify_viewer.cjs) compares both viewer modes with the compiled Rattle executable on all 1,797 test rows and checks keyboard editing, drawing, CSV export and malformed files. It needs Node.js, Chromium and Playwright Core for testing only. Set `CHROMIUM` to your local Chromium executable.

```sh
npm install --prefix "$run/browser" --ignore-scripts playwright-core@1.66.1
NODE_PATH="$run/browser/node_modules" CHROMIUM="$CHROMIUM" \
  node check/classify_viewer.cjs "$run/digits"
```

## Data

E. Alpaydin and C. Kaynak (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [dataset description](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) identifies 30 writers in training and 13 different writers in testing. The demo saves unchanged copies of `optdigits.tra` and `optdigits.tes` as `train.csv` and `test.csv`. It also writes the first four test rows without their labels to `pixels.csv`.
