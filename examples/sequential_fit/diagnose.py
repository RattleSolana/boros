#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare a proposed Optdigits model to training replay without the original result."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import digits
from one_bit import BIN, pinned, program, require

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verify.differences import explain
from verify.packet import read


def diagnose(training, submitted, binary):
    identity = pinned("diff_net", binary)
    raw = read(submitted, 38512)
    header = struct.pack("<8sI", b"BOROSDG1", digits.EPOCHS)
    require(len(raw) == 38512 and raw[:12] == header, "expected a 120-epoch BOROSDG1 file")
    claim = raw[12:]
    with tempfile.TemporaryFile() as stream:
        stream.write(struct.pack("<4sI", b"DIF1", len(claim)))
        stream.write(claim)
        digits.request(training, None, stream)
        stream.seek(0)
        request = hashlib.file_digest(stream, "sha256").hexdigest()
        mask = program(binary, stream, 0)
    result = explain(mask, claim, (64, 64, 10))
    return {
        "executable_sha256": identity, "request_sha256": request,
        "training_sha256": digits.TRAIN_SHA256, "updates": digits.UPDATES,
        **result,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("training", type=Path, help="official Optdigits training CSV")
    cli.add_argument("submitted", type=Path, help="candidate 120-epoch BOROSDG1 file")
    cli.add_argument("--binary", type=Path, default=BIN / "diff_net/diff_net")
    args = cli.parse_args()
    try:
        result = diagnose(args.training, args.submitted, args.binary)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["match"] else 1


if __name__ == "__main__":
    sys.exit(main())
