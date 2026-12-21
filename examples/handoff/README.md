# Pass a signed neural network between three workers

Three workers train the same classifier for 40 epochs apiece. Each starts in a fresh process, checks the previous worker’s signed checkpoint and replays every update from the agreed seed before continuing. An auditor checks all four receipts, including initialization, and trains an uninterrupted 120-epoch reference.

On [UCI Optdigits](https://doi.org/10.24432/C50P49), all **38,500 parameter bytes** matched the reference. The classifier got **1,732 of 1,797** held-out digits right. Then we had the final worker sign a result with one changed bit. The signature and new digest checked out. Every predicted digit stayed the same. **Training replay rejected the result.**

## Reproduce both runs

Start in the source tree with the [pinned Rattle toolchain](../../README.md#run-the-proof) on x86-64 Linux with AVX2. Use a Python 3.11+ virtual environment.

```sh
python3 -m pip install -r boros_run/requirements.txt
sh scripts/build-runtime.sh "$RATTLE"
python3 -B examples/handoff/check.py
```

The quick run learns all four XOR cases. It also tests a wrong signer, stale digest, wrong interval, duplicate and out-of-order receipts, changed model scale, changed early learning rate, reversed rows and a signed arithmetic error. The rate change affects only the first epoch. The worker rejects the assignment even though that result replays correctly under its own schedule.

For the larger run, reuse the CSV directory from [the digit demo](../../docs/demos.md#recognize-handwritten-digits).

```sh
python3 -B examples/handoff/check.py --digits "$run/digits"
```

The handoff runs offline. It checks the official file digests for `train.csv` and `test.csv` before using their rows. Both runs use temporary keys and remove the working directories on exit. Fresh keys change the signed file digests each time. The parameter digest stays fixed.

| Receipt | Epochs completed | Optdigits updates |
| --- | ---: | ---: |
| Initializer | 0 | 0 |
| Worker A | 40 | 2,400 |
| Worker B | 80 | 4,800 |
| Worker C | 120 | 7,200 |

Optdigits uses 3,823 training rows, a 64 → ReLU(64) → 10 classifier, input scale 16, batches of 64 and a learning rate of 0.0625. XOR uses 2 → ReLU(8) → 2, scale 1, batches of 4 and a learning rate of 0.1. Both use initialization seed 12345 and shuffle seed 1709.

The Optdigits parameter SHA-256 is `728e7717ea9e36429870b1809fff98b286a457fd413ef94c5247278e821580e9`. The [one-bit experiment](../../docs/one-bit.md) changes 1,644 of 17,970 raw scores. The diagnostic receives the edited model and training rows, reconstructs the expected parameters and locates bit 0 of byte 38,492 in the second layer’s bias for digit 9.

## Run the steps separately

In this local XOR simulation the shell records each sender’s printed digest. The four signing keys stay in separate directories. Use a new output filename for each checkpoint. Add `--digits "$run/digits"` to each `init`, `advance` and `audit` command for the full classifier.

```sh
(
  set -eu
  d=$(mktemp -d)
  trap 'rm -rf -- "$d"' EXIT
  h=examples/handoff/handoff.py
  for key in init a b c
  do
    python3 -B -m boros_run keygen "$d/$key"
  done
  p0=$(python3 -B "$h" init --sign-with "$d/init" --out "$d/0.bnet")
  p40=$(python3 -B "$h" advance "$d/0.bnet" --completed 0 --epochs 40 \
    --owner "$d/init/public.hex" --expect "$p0" --sign-with "$d/a" --out "$d/40.bnet")
  p80=$(python3 -B "$h" advance "$d/40.bnet" --completed 40 --epochs 40 \
    --owner "$d/a/public.hex" --expect "$p40" --sign-with "$d/b" --out "$d/80.bnet")
  p120=$(python3 -B "$h" advance "$d/80.bnet" --completed 80 --epochs 40 \
    --owner "$d/b/public.hex" --expect "$p80" --sign-with "$d/c" --out "$d/120.bnet")
  python3 -B "$h" audit --epochs 120 \
    --stage "$d/0.bnet" "$d/init/public.hex" "$p0" \
    --stage "$d/40.bnet" "$d/a/public.hex" "$p40" \
    --stage "$d/80.bnet" "$d/b/public.hex" "$p80" \
    --stage "$d/120.bnet" "$d/c/public.hex" "$p120"
)
```

## What the auditor trusts

For separate participants, independently agree on the recipe, ordered training data and each participant’s public key. Obtain the expected checkpoint digest from a trusted record before accepting each file. A digest supplied solely by the sender alongside an unexpected file cannot establish freshness. Transfer only the signed checkpoint and public information. Keep private keys local.

These are local simulations of sequential training. Every worker needs all the training data and spends time replaying the prefix. The receipts contain cumulative results and schedules. They do not commit to the preceding file’s digest or attest which machine performed the work. The auditor needs all four independent pins and signer assignments to check the run.

The [Rattle programs](../sequential_fit/README.md) check the arithmetic over the supplied inputs. Python prepares the data, checks the assignment, uses the [existing signing API](../../boros_run/README.md), and computes metrics. These host steps sit outside the proof. The example provides no process isolation or data privacy.

Optdigits is by Alpaydin and Kaynak (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
