# Locate every bit that differs from replay

Given the initial layers, batches, learning rates and **one proposed checkpoint**, `diff_net` reruns the training calculation. It returns a bit mask the same length as the trained layer records. A set bit means that the supplied value differs at that position. The original final checkpoint and a suspected offset are never supplied to the executable.

[Executable](src/main.rt) · [Contract](specs/Lib.antt) · [Proof](proofs/Lib.antt) · [Measured reports](result.json)

## One bit in 38,500 bytes

The [handwriting experiment](../../../docs/one-bit.md) compares two 64 → 64 → 10 checkpoints. Both predicted exactly the same 1,797 digits. We submitted each file separately, with the same 7,200 training updates.

| Report | Original | Edited |
| --- | ---: | ---: |
| Bytes compared | 38,500 | 38,500 |
| Set bits in the output | 0 | 1 |
| Nonzero byte offset | — | 38,492 |
| Mask at that offset | `00000000` | `00000001` |
| Expected byte | `10101010` | `10101010` |
| Submitted byte | `10101010` | `10101011` |

Offset 38,492 is in the second layer, in the low byte of the bias for digit 9. The first layer takes 33,290 bytes. The second starts with a 10-byte header and 640 eight-byte weights, then ten biases. Its final bias begins at `33290 + 10 + 640 × 8 + 9 × 8 = 38492`. The surrounding 12-byte `BOROSDG1` file header is excluded. The difference mask locates changes to final parameters. It cannot tell when or why a file changed.

## Reproduce the result

Start with the [one-bit experiment](../../../docs/one-bit.md#reproduce-the-experiment), keeping its `run` variable. From the repository root, build the new executable and run the independent checks.

```sh
bazel build --jobs=1 --lockfile_mode=error //examples/sequential_fit/diff_net
diff_net=bazel-bin/examples/sequential_fit/diff_net/diff_net
cmp "$diff_net" "$diff_net.verdict"
test ! -e "$diff_net.verdict.axioms"
python3 -B check/diff_net.py "$diff_net" --digits "$run/digits"
```

To see the report, first create a candidate. This step introduces the edit. Change the byte or bit to try a different case.

```sh
python3 - "$run/digits/digits.bin" "$run/candidate.bin" <<'PY'
from pathlib import Path
import sys

candidate = bytearray(Path(sys.argv[1]).read_bytes())
candidate[-8] ^= 1
with Path(sys.argv[2]).open("xb") as out:
    out.write(candidate)
PY
```

Now submit the proposed model and training CSV. The [driver](../diagnose.py) checks the executable digest, builds the schedule, reads the mask and prints a JSON report. It returns 0 for a match, 1 for differences and 2 for a request or runtime error.

```sh
status=0
python3 -B examples/sequential_fit/diagnose.py \
  "$run/digits/train.csv" "$run/candidate.bin" || status=$?
test "$status" = 1
```

## DIF1 for other networks

On stdin, supply an eight-byte header, a candidate layer payload and one complete [FIT1 request](../README.md). The candidate uses the exact byte length of the expected layer stack. Its contents can be arbitrary, including damaged layer headers.

| Byte range | Data |
| --- | --- |
| 0–3 | ASCII `DIF1` |
| 4–6 | Little-endian candidate length in bytes, unsigned 24-bit |
| 7 | Zero |
| 8 onward | Candidate followed by the FIT1 request, then EOF |

The complete input must fit in 301,989,888 bytes. The Rattle proof ties every byte written on a normal exit 0 to the XOR of the submitted and replayed layers. The executable returns 1 for rejected requests and 2 for handled I/O errors. Ignore partial output on failure. **Exit 0 means a complete report. Check that all mask bytes are zero before treating a candidate as a match.** For a simple acceptance decision use [the SEQ1 verifier](../verify_net/src/main.rt).

The [host annotations](../../../verify/differences.py) count bits, recover the expected layer header and identify the first 16 changed bytes. Offsets, weight indices, outputs and bits start at zero. Layer numbering starts at one. The raw mask covers the entire claim. Python interpretation, dataset selection and the decision to trust the training recipe remain outside the [proof boundary](../../../docs/verification.md#trust-boundary). Anyone with the mask and candidate can reconstruct the replayed weights.
