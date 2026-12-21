# Train through the proof-enabled API

[This x86 program](src/main.rt) uses [`boros::Tensor` and `boros::Linear`](../../rattle/boros/src/lib.rt) to fit two observations, save the parameters to bytes and resume training. The public methods have shape and numerical contracts. The whole-program contract requires exit code zero.

From the project root with the [pinned tools](../../README.md#run-the-proof), run

```sh
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/workflow
./bazel-bin/examples/workflow/workflow && echo 'Workflow passed'
```

The program checks a weight of 1.9375 and a bias of 0.96875 after reloading and taking the fifth step. The sum of squared errors falls from 0.0390625 to 0.009765625 on that last step. The encoded checkpoint occupies 26 bytes in memory.

Two more cases exercise the interface. `composition` tests dot products, matrix multiplication, reshape, ReLU, row broadcasting, elementwise updates and invalid inputs. `four_outputs` fits four outputs simultaneously, checks that the original layer is unchanged and rejects a malformed checkpoint.

To see what happens below this interface, read the [lower-level regression example](../regression/README.md). To work with files, try the separate [experimental CSV CLI](../csv/README.md).
