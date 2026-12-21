# Start a verified Boros project

Build a small forecasting program in its own directory. It learns a line, reloads a checkpoint, trains one more step and predicts a value for an input it never saw during training.

Start in the Boros checkout on x86-64 Linux with AVX2 and the [pinned Rattle toolchain](../README.md#run-the-proof). Set `RATTLE` to the root of that Git checkout. Choose a new directory outside both checkouts.

```sh
sh scripts/new-project.sh "$RATTLE" ../forecast
cd ../forecast
sh verify.sh
```

The first build checks the standard library and Boros, so it can take several minutes. A successful run prints `Verified forecast exited successfully.` and the SHA-256 digest of `bazel-bin/forecast`. Later builds reuse Bazel's work.

## What the program proves

Open [`src/main.rt`](../scripts/templates/new-project/main.rt) in the new project. The training points `(1, 3)` and `(-1, -1)` lie on `y = 2x + 1`. Starting at zero, the model takes four full-batch SGD steps at rate 0.125. It serializes and decodes its parameters in memory, then takes a fifth step. The resulting weight is 1.9375 and the bias is 0.96875.

```rust
let Some(query) = Tensor::cpu(&[2.0], 1, 1) else { return 7; };
let Some(prediction) = next.forward(&query) else { return 8; };
let value = prediction.values()[0];
if value != 4.84375 { return 9; }
```

The function promises `ensures { result ≡ 0 }`. Each failure path returns a different nonzero code. Rattle must establish that every operation succeeds and the new prediction equals **4.84375** for this program. The ideal line gives 5, which differs from the model after five steps.

The generated [`proofs/Lib.antt`](../scripts/templates/new-project/Lib.antt) selects Rattle’s automatic tactic. After edits, inspect any unsolved goal before changing the claim. A correct calculation can also need an additional proof.

**Try breaking the proof.** Change `4.84375` to `5.0` in the prediction check and run `sh verify.sh`. Rattle rejects the claim during the build. Restore the expected value and rerun the command. When changing the data or step count, update the expected result to test the new calculation.

The [verification script](../scripts/templates/new-project/verify.sh) builds `//:forecast` with one Bazel job and a locked module graph. It checks that the executable matches a nonempty Rattle verdict byte for byte and has no separate verdict axiom list before running it. The proof concerns this fixed calculation under [Rattle's assumptions](verification.md#trust-boundary). It makes no prediction about the accuracy of a model on other data.

## Use Boros from your own code

The generated [BUILD.bazel](../scripts/templates/new-project/BUILD.bazel.in) imports the public crate from a separate Bazel module.

```python
load("@rattle//bazel:rules.bzl", "rattle_binary")

rattle_binary(
    name = "forecast",
    deps = ["@boros//boros", "@rattle//library/std"],
)
```

Edit `src/main.rt` in your project and keep `use boros::{Linear, Tensor};`. The [API guide](api.md) describes the available operations. If you change the target name, update its label and executable path in `verify.sh` as well.

The [generator](../scripts/new-project.sh) copies the Bazel version and lockfile. It writes no files in either dependency. The [new root module](../scripts/templates/new-project/MODULE.bazel.in) declares local paths for both dependencies because [Bazel uses only the root module's overrides](https://bazel.build/rules/lib/globals/module#local_path_override). Its relative links under `third_party/` are ignored by Git. They point to live source trees, so record the Boros revision you tested when sharing a project.

On another machine, clone the same revisions, bootstrap Rattle and set `BOROS` and `RATTLE` to the two checkout roots. From a fresh checkout of your project, recreate the links.

```sh
mkdir -p third_party
ln -sr -- "$BOROS" third_party/boros
ln -sr -- "$RATTLE/rattle" third_party/rattle
sh verify.sh
```

For a release check, set `BOROS_STRICT_TOOLCHAIN=1` to also require the recorded compiler digest. From the Boros root, `python3 -B check/project.py "$RATTLE"` runs [the full starter test](../check/project.py) in a disposable project with that strict check. It verifies the good program, requires a theorem failure for the wrong prediction and compares the restored executable digest. Add `--artifacts NEW_DIRECTORY` to keep the executable and report.
