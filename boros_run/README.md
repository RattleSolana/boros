# Exchange verifiable Linear training runs

Two people can train different output columns without a shared process or a server. The coordinator signs a schedule. Each worker signs its own result. Anyone with the batch and the trusted coordinator key can check each reply, reassemble the model and check it again against the original problem. For a saved run the recipient also needs an independently trusted checkpoint digest.

The [Rattle worker](../examples/linear_fit/README.md) trains each assignment. The [Rattle verifier](../verify/README.md) checks the binary64 calculation by recomputing it. The Python host uses [Ed25519 from cryptography](https://cryptography.io/en/latest/hazmat/primitives/asymmetric/ed25519/) to authenticate statements. The host, signatures, input preparation and file handling are outside the AnTT proof. This is an experimental protocol with no independent security audit.

## Run the two-worker demo

Use the [pinned x86-64 toolchain](../README.md#run-the-proof) and start in the repository root. The demo makes three temporary signing keys and removes them on exit. It leaves public records and a model in a new directory.

```sh
run=$(mktemp -d)
python3 -m venv "$run/env"
. "$run/env/bin/activate"
python3 -m pip install -r boros_run/requirements.txt
sh scripts/link-rattle.sh "$RATTLE"
bazel build --jobs=1 --lockfile_mode=error //verify //examples/linear_fit
python3 -B -m boros_run demo --out "$run/demo"
```

The first worker computes one output and the second computes two. Replies arrive at the combiner in reverse slot order. After four updates and one resumed update, the weights are `[1.9375, -0.96875, 2.90625]` and the bias is `[0.96875, -0.96875, 1.9375]`. The full 58-byte layer must match uninterrupted training. The two checkpoint digests change each time because every demo uses new keys and assignments.

## Use separate machines

Run the following commands to try all roles locally after the setup above. In a real exchange each person generates and keeps **only their own signing directory** on their machine. The private PKCS#8 files are unencrypted and require owner-only permissions. Use a trusted filesystem and a protected parent directory outside the checkout. Exchange only the public key files through an authenticated channel. Agree on the coordinator key independently of the run.

```sh
python3 -B -m boros_run keygen "$run/owner"
python3 -B -m boros_run keygen "$run/left"
python3 -B -m boros_run keygen "$run/right"
data="$run/train.csv"
printf '1,3,-2,5\n-1,-1,0,-1\n' > "$data"
owner="$run/owner/public.hex"
```

The coordinator sets the rate, step budget, batch and worker keys. `--workers` order assigns complete output columns. Worker *i* out of *p* gets the half-open interval from `floor(n*i/p)` to `floor(n*(i+1)/p)`. Both workers need the original CSV including **all** targets.

```sh
python3 -B -m boros_run assign --key "$run/owner" --data "$data" \
  --outputs 3 --steps 4 --rate 0.125 \
  --workers "$run/left/public.hex" "$run/right/public.hex" --out "$run/one.bplan"
```

Send the signed plan to the workers. The default worker sends each partition to the pinned LIN1 program. Select another copy of the same checked executable with `--linear-fit PATH`. The legacy `--worker PATH` option explicitly selects an experimental CSV program. Each choice is local. A plan cannot select an executable.

```sh
for name in left right; do
  python3 -B -m boros_run work --key "$run/$name" --owner "$owner" --data "$data" \
    --plan "$run/one.bplan" --out "$run/$name.breply"
done
```

Any participant can check one reply. Combine accepts exactly one signed reply per worker in any arrival order. It checks the full original model after assembling rows. A failed replay leaves the old checkpoint intact.

```sh
python3 -B -m boros_run check --owner "$owner" --data "$data" \
  --plan "$run/one.bplan" --reply "$run/left.breply"
head1=$(python3 -B -m boros_run combine --owner "$owner" --data "$data" \
  --plan "$run/one.bplan" --replies "$run/right.breply" "$run/left.breply" \
  --out "$run/one.brun")
printf 'Keep this trusted checkpoint digest separately: %s\n' "$head1"
```

Move the `.brun` and original training data to the receiver. Provide the public key and selected digest independently. The receiving machine can rebuild [the verifier](../verify/README.md) locally or use an existing trusted copy with `--verifier PATH`. It checks the [pinned executable digest](../verify/verdict.sha256) before each replay. The recipient needs no signing key and no CSV training program.

```sh
python3 -B -m boros_run verify --owner "$owner" --data "$data" \
  --checkpoint "$run/one.brun" --expect "$head1" --export "$run/one.bin"
```

### Continue from the trusted head

Every party checks the prior history before continuing. The coordinator can change the rate and rotate worker keys. This round assigns all three outputs to one worker. Save the printed `head2` independently before accepting further work.

```sh
python3 -B -m boros_run assign --key "$run/owner" --data "$data" \
  --previous "$run/one.brun" --expect "$head1" --outputs 3 --steps 1 --rate 0.125 \
  --workers "$run/right/public.hex" --out "$run/two.bplan"
python3 -B -m boros_run work --key "$run/right" --owner "$owner" --data "$data" \
  --previous "$run/one.brun" --expect "$head1" --plan "$run/two.bplan" \
  --out "$run/last.breply"
head2=$(python3 -B -m boros_run combine --owner "$owner" --data "$data" \
  --previous "$run/one.brun" --expect "$head1" --plan "$run/two.bplan" \
  --replies "$run/last.breply" --out "$run/two.brun")
printf 'New checkpoint digest: %s\n' "$head2"
python3 -B -m boros_run verify --owner "$owner" --data "$data" \
  --checkpoint "$run/two.brun" --expect "$head2" --export "$run/two.bin"
cmp "$run/two.bin" "$run/demo/parameters.bin"
```

## What to trust

| Record | What it binds |
| --- | --- |
| `BPLAN1` | Coordinator key, run ID, fresh assignment nonce, previous checkpoint digest, round and completed step counts, batch digest and dimensions, exact rate bits, steps, starting layer, ordered worker keys |
| `BREPLY1` | SHA-256 of the signed plan, worker slot, claimed executable digest, exact resulting layer |
| `BRUN1` | Ordered signed plans and replies from zero. The head is SHA-256 of the complete canonical file. The next signed plan binds that head. |

- Verification checks signatures and the arithmetic of **every round**. Each signature establishes what the key holder claimed. It cannot establish which computer ran a job, whether the worker performed the computation, the true executable used, or a unique history. Two schedules can [yield identical weights](../examples/replay/README.md).
- A previous valid checkpoint is still valid on its own. Obtain the current head from a trusted, independent source and store it outside the bundle. Reading `--expect` from the received bundle defeats rollback detection. An owner can authorize multiple successors. There is no consensus or automatic branch selection.
- Replaying all shards and their combined result costs roughly two full fits per round, plus process launches and signature checks. There is no succinct proof, privacy-preserving training or claim of a distributed speedup. Protect both data and checkpoints. The batch digest and model may reveal information about the data.
- Only use trusted local programs and regular files in private directories. Protect the host, keys, local digest pins and verifier from modification. Key storage and revocation are the operator's responsibility. The pinned digest identifies bytes. Trust in those bytes depends on the [Rattle build and proof boundary](../docs/verification.md#trust-boundary).

### Format and limits

This version supports one fixed full batch for Linear regression, 1–64 rows, features and targets, 1–64 rounds, 1–255 SGD updates per round and at most one worker per output. Inputs, targets, rates and parameters must be in the [verifier's numerical domain](../verify/README.md#request-format). A checkpoint is at most 16 MiB. The CSV is external. SHA-256 binds its parsed, ordered little-endian binary64 values including signed zero, so harmless differences in decimal spelling and line endings are allowed.

Records are compact sorted-key JSON with ASCII strings, lowercase hexadecimal byte fields, integer counters and one terminal LF. [The signing code](signing.py) separates assignment and reply messages by domain. [The protocol](protocol.py) validates all fields and links. The host writes to a fresh file, syncs its content, links it at a new destination and syncs the directory. It requires a local filesystem supporting hard links and directory sync.

Run `python3 -B check/signed.py bazel-bin/examples/linear_fit/linear_fit bazel-bin/verify/verify --checked` to exercise the full exchange including a correctly signed but incorrect result, altered merges, malformed records, key rotation, old checkpoints and uneven output groups.
