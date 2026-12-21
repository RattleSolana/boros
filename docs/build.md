# Build Boros from source

## Run the proof

Use x86-64 Linux with AVX2, Git, GCC, Bash, the GNU command-line tools, Python 3.11+ and Bazelisk installed as `bazel`. The [Bazel version](../.bazelversion) is pinned. Boros uses a bootstrapped compiler at `$RATTLE/rattle/build/rattle`.

<details>
<summary><strong>Starting from scratch? Get the pinned Rattle compiler</strong></summary>

Install rustup and read the [upstream bootstrap instructions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-from-source). The first bootstrap requires network access and can take several hours. Upstream recommends 32 GiB of memory for this step.

```sh
git clone https://github.com/RattleSolana/boros.git
cd boros
export RATTLE="$(dirname "$PWD")/rattle"
git clone https://github.com/anthropics/rattle.git "$RATTLE"
git -C "$RATTLE" checkout --detach "$(cat RATTLE_REVISION)"
(cd "$RATTLE/antt" && rustup target add x86_64-unknown-linux-musl)
(cd "$RATTLE/rattle" && ./bootstrap.sh)
```

</details>

From the Boros root, point `RATTLE` at the root of your [pinned checkout](../RATTLE_REVISION) and run

```sh
export RATTLE="${RATTLE:-../rattle}"
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //examples/workflow
./bazel-bin/examples/workflow/workflow && echo 'Verified training and reload passed'
```

The program is silent on success. The full release check builds the proof-enabled executables in a fresh workspace, compares their bytes with Rattle's verdicts, runs them and checks that deliberate mistakes fail for the expected reasons.

<details>
<summary><strong>Run the full check and audit the benchmark</strong></summary>

```sh
run=$(mktemp -d)
sh scripts/check.sh "$RATTLE" "$run/artifacts"
(cd "$run/artifacts" && sha256sum --check SHA256SUMS)
sh scripts/audit-benchmarks.sh
```

The output directory must be new. Omit the second argument to `scripts/check.sh` for a disposable check. This requires a clean Rattle checkout and the recorded [compiler digest](../RATTLE_COMPILER.sha256). If your digest differs, review your compiler build before claiming reproduction. Installing CPU PyTorch adds optional gradient comparisons. Installing [cryptography](../boros_run/requirements.txt) adds signed run tests. The benchmark audit uses only Python's standard library.

</details>

**Try breaking the proof.** In [the SIMD loop](../rattle/linalg/src/lanes.rt), replacing `acc = acc + p;` with `acc = acc + acc;` drops the new product. That code type-checks, but it violates the [ordered accumulation proof](../rattle/linalg/proofs/Lanes.antt). The [negative tests](../check/proof.py) do this in disposable copies.

### Start a separate Rattle project

Create a [standalone forecast example](new-project.md) that depends on this checkout. It trains on two points, resumes from a checkpoint and proves a prediction of **4.84375** for a new input. Change that expectation to 5 and the proof fails.

```sh
sh scripts/new-project.sh "$RATTLE" ../forecast
(cd ../forecast && sh verify.sh)
```
