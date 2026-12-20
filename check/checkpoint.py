#!/usr/bin/env python3
"""Test the Linear checkpoint codec through an unproved x86 driver."""

import argparse
import math
import random
import struct
import subprocess
import tempfile
from pathlib import Path

from toolchain import build

SOURCE = r"""
#![dialect(Rust)]
use checkpoint::{encode_linear, decode_linear};
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let input = std::fs::read(&args[2]).unwrap();
    let result = if args[1] == "encode" {
        let k: usize = args[4].parse().unwrap();
        let n: usize = args[5].parse().unwrap();
        let wc: usize = args[6].parse().unwrap();
        let mut values: Vec<f64> = Vec::new();
        let mut i = 0;
        while i + 8 <= input.len() {
            values.push(f64::from_le_bytes([input[i], input[i+1], input[i+2], input[i+3], input[i+4], input[i+5], input[i+6], input[i+7]]));
            i += 8;
        }
        if i != input.len() || wc > values.len() { std::process::exit(3); }
        encode_linear(&values[..wc], &values[wc..], k, n)
    } else {
        match decode_linear(&input) {
            Some((k, n, w, b)) => encode_linear(&w, &b, k, n),
            None => None,
        }
    };
    match result {
        Some(bytes) => std::fs::write(&args[3], &bytes).unwrap(),
        None => std::process::exit(4),
    }
}
"""
MAGIC = b"BOROSLN1"
LIMIT = 2.0**200


def packed(values):
    return b"".join(struct.pack("<d", x) for x in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    args = parser.parse_args()
    rng = random.Random(20261220)
    with tempfile.TemporaryDirectory(prefix="boros-checkpoint-") as directory:
        root = Path(directory)
        source, binary = root / "main.rt", root / "codec"
        source.write_text(SOURCE)
        build(args.rattle_repo, binary, "checkpoint_check", source)
        inp, out = root / "input.bin", root / "output.bin"

        def call(mode, data, k=0, n=0, wc=0, accepted=True):
            inp.write_bytes(data)
            out.unlink(missing_ok=True)
            cmd = [str(binary), mode, str(inp), str(out)]
            if mode == "encode":
                cmd += [str(k), str(n), str(wc)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            if accepted:
                assert run.returncode == 0 and out.exists(), (mode, run.returncode, run.stderr)
                return out.read_bytes()
            assert run.returncode == 4 and not out.exists(), (mode, run.returncode, run.stderr)

        # Cover empty input features, edge shapes, signed zero, subnormals,
        # extreme permitted values and deterministic mixed finite values.
        specials = [0.0, -0.0, 5e-324, -5e-324, LIMIT, -LIMIT]
        shapes = [(0, 1), (1, 1), (1, 64), (64, 1), (64, 64), (7, 9)]
        shapes += [(rng.randrange(65), rng.randrange(1, 65)) for _ in range(12)]
        for k, n in shapes:
            values = [rng.uniform(-1000.0, 1000.0) for _ in range(k * n + n)]
            for i, x in enumerate(specials[: len(values)]):
                values[i] = x
            body = packed(values)
            expected = MAGIC + bytes([k, n]) + body
            encoded = call("encode", body, k, n, k * n)
            assert encoded == expected, (k, n, "encode differs from Python struct")
            decoded = call("decode", expected)
            assert decoded == expected, (k, n, "decode/re-encode changed bits")

        # Reject every header-byte corruption, every small-file truncation,
        # overlarge dimensions, zero output width and trailing data.
        valid = MAGIC + bytes([1, 1]) + packed([1.0, -0.0])
        for i in range(8):
            bad = bytearray(valid)
            bad[i] ^= 1
            call("decode", bytes(bad), accepted=False)
        for i in range(len(valid)):
            call("decode", valid[:i], accepted=False)
        for k, n in [(65, 1), (255, 1), (1, 0), (1, 65), (1, 255)]:
            call("decode", MAGIC + bytes([k, n]) + packed([0.0] * 3), accepted=False)
        call("decode", valid + b"\0", accepted=False)
        call("encode", packed([1.0, 2.0]), 1, 0, 1, accepted=False)
        call("encode", packed([1.0, 2.0]), 65, 1, 1, accepted=False)
        call("encode", packed([1.0, 2.0]), 1, 65, 1, accepted=False)
        # Incorrect buffer lengths, independently of dimension validation.
        call("encode", packed([1.0]), 1, 1, 1, accepted=False)
        call("encode", packed([1.0, 2.0, 3.0]), 1, 1, 2, accepted=False)
        for bad in [
            math.inf,
            -math.inf,
            math.nan,
            math.nextafter(LIMIT, math.inf),
            -math.nextafter(LIMIT, math.inf),
        ]:
            for index in (0, 1):
                values = [1.0, 2.0]
                values[index] = bad
                body = packed(values)
                call("encode", body, 1, 1, 1, accepted=False)
                call("decode", MAGIC + bytes([1, 1]) + body, accepted=False)
    print("checkpoint codec bitwise roundtrips and malformed inputs passed")


if __name__ == "__main__":
    main()
