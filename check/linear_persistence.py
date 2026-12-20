#!/usr/bin/env python3
"""Compile an unproved Linear parameter export/import round-trip on x86 Linux."""

import math
import struct
import tempfile
from pathlib import Path

import tensor_bounds

CASES = {
    "linear_round_trip": (
        """
let weight = Tensor::cpu(&[0.0, 0.0, 0.0, 0.0], 2, 2);
let bias = Tensor::cpu(&[0.0, 0.0], 1, 2);
let original = Linear::new(weight, bias);
let x = Tensor::cpu(&[-0.0, 2.0], 1, 2);
let y = Tensor::cpu(&[2.0, 3.0], 1, 2);
let before = original.forward(&x);
let before_loss = (before.values()[0] - 2.0) * (before.values()[0] - 2.0)
    + (before.values()[1] - 3.0) * (before.values()[1] - 3.0);
let mut trained = original;
for _ in 0..8 { trained = trained.step(&x, &y, 0.001); }
let after = trained.forward(&x);
let after_loss = (after.values()[0] - 2.0) * (after.values()[0] - 2.0)
    + (after.values()[1] - 3.0) * (after.values()[1] - 3.0);
assert!(after_loss < before_loss);
let w = trained.weight();
let b = trained.bias();
assert!(w.rows() == 2 && w.cols() == 2);
assert!(b.rows() == 1 && b.cols() == 2);
let restored = Linear::new(Tensor::cpu(w.values(), w.rows(), w.cols()), Tensor::cpu(b.values(), b.rows(), b.cols()));
let a = trained.forward(&x);
let c = restored.forward(&x);
assert!(a.values().len() == c.values().len());
for i in 0..a.values().len() { assert!(a.values()[i] == c.values()[i]); }
""",
        True,
    )
}


def main():
    repo = tensor_bounds.rattle_arg()
    with tempfile.TemporaryDirectory(prefix="boros-linear-files-") as temp:
        model = str(Path(temp) / "model.bin")
        malformed = Path(temp) / "bad.bin"
        malformed.write_bytes(b"BOROSLN1\x01\x01")
        bad_magic = Path(temp) / "magic.bin"
        bad_magic.write_bytes(b"NOTVALID\x01\x01" + bytes(16))
        oversized = Path(temp) / "oversized.bin"
        oversized.write_bytes(b"BOROSLN1\x41\x01")
        trailing = Path(temp) / "trailing.bin"
        trailing.write_bytes(b"BOROSLN1\x01\x01" + bytes(17))
        zero = str(Path(temp) / "zero.bin")
        signed = str(Path(temp) / "signed.bin")
        # Each file is otherwise well formed. Exercise both parameter
        # buffers, including values just beyond the exact binary64 limit.
        rejected = []
        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
            math.nextafter(2.0**200, math.inf),
            -(2.0**201),
        ):
            for params in ((value, 0.0), (0.0, value)):
                path = Path(temp) / f"numeric-{len(rejected)}.bin"
                path.write_bytes(b"BOROSLN1\x01\x01" + struct.pack("<2d", *params))
                rejected.append(f'assert!(Linear::load("{path}").is_err());')
        boundary = Path(temp) / "boundary.bin"
        boundary.write_bytes(b"BOROSLN1\x01\x01" + struct.pack("<2d", 2.0**200, -(2.0**200)))
        zero_width = Path(temp) / "zero-width.bin"
        zero_width.write_bytes(b"BOROSLN1\x01\x00")
        maximum = Path(temp) / "maximum.bin"
        maximum.write_bytes(b"BOROSLN1\x40\x40" + struct.pack("<d", -0.0) * 4160)
        overlong = Path(temp) / "overlong.bin"
        overlong.write_bytes(maximum.read_bytes() + b"x")
        missing = Path(temp) / "missing.bin"
        invalid = "\n".join(rejected)
        CASES["file_round_trip"] = (
            f'''
    {invalid}
    assert!(Linear::load("{boundary}").is_ok());
    assert!(Linear::load("{zero_width}").is_err());
    let maximum = Linear::load("{maximum}").unwrap();
    let bytes = maximum.to_bytes().unwrap();
    assert!(bytes.len() == 33290);
    let decoded = Linear::from_bytes(&bytes).unwrap();
    assert!(decoded.weight().values()[4095].to_bits() == (-0.0f64).to_bits());
    assert!(decoded.bias().values()[63].to_bits() == (-0.0f64).to_bits());
    assert!(decoded.to_bytes().unwrap() == bytes);
    assert!(matches!(Linear::from_bytes(&bytes[..33289]), Err(nn::LinearFileError::InvalidFormat)));
    assert!(matches!(Linear::load("{overlong}"), Err(nn::LinearFileError::InvalidFormat)));
    assert!(matches!(Linear::load("{missing}"), Err(nn::LinearFileError::Io(_))));
    let layer = Linear::new(Tensor::cpu(&[-0.0, 2.0], 1, 2), Tensor::cpu(&[3.0, 4.0], 1, 2));
    let train_x = Tensor::cpu(&[2.0], 1, 1);
    let target = Tensor::cpu(&[0.0, 0.0], 1, 2);
    let mut trained = layer;
    for _ in 0..8 {{ trained = trained.step(&train_x, &target, 0.001); }}
    assert!(trained.save_new("{model}").is_ok());
    assert!(trained.save_new("{model}").is_err());
    let restored = Linear::load("{model}").unwrap();
    let resumed = restored.try_fit(&train_x, &target, 0.001, 7).unwrap();
    let continued = trained.try_fit(&train_x, &target, 0.001, 7).unwrap();
    for i in 0..2 {{ assert!(resumed.weight().values()[i].to_bits() == continued.weight().values()[i].to_bits()); assert!(resumed.bias().values()[i].to_bits() == continued.bias().values()[i].to_bits()); }}
    let x = Tensor::cpu(&[2.0], 1, 1);
    let a = trained.forward(&x);
    let b = restored.forward(&x);
    assert!(a.values()[0] == b.values()[0] && a.values()[1] == b.values()[1]);
    let raw = Linear::new(Tensor::cpu(&[-0.0, 2.0], 1, 2), Tensor::cpu(&[3.0, 4.0], 1, 2));
    assert!(raw.save_new("{signed}").is_ok());
    assert!(Linear::load("{signed}").unwrap().weight().values()[0].to_bits() == (-0.0f64).to_bits());
    assert!(Linear::load("{malformed}").is_err());
    assert!(Linear::load("{bad_magic}").is_err());
    assert!(Linear::load("{oversized}").is_err());
    assert!(Linear::load("{trailing}").is_err());
    let empty = Linear::new(Tensor::cpu(&[], 1, 0), Tensor::cpu(&[], 1, 0));
    assert!(empty.save_new("{zero}").is_err());
    ''',
            True,
        )
        tensor_bounds.run_cases(repo, CASES)
        if Path(zero).exists():
            raise AssertionError("rejected checkpoint created a file")

        # Independently decode the emitted format and check training numerics.
        data = Path(model).read_bytes()
        if len(data) != 42 or data[:10] != b"BOROSLN1\x01\x02":
            raise AssertionError("unexpected file header or length")
        values = struct.unpack("<4d", data[10:])
        weights, biases = [-0.0, 2.0], [3.0, 4.0]
        for _ in range(8):
            errors = [2.0 * weights[j] + biases[j] for j in range(2)]
            weights = [weights[j] - 0.001 * (4.0 * errors[j]) for j in range(2)]
            biases = [biases[j] - 0.001 * (2.0 * errors[j]) for j in range(2)]
        if not all(
            math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
            for a, b in zip(values, weights + biases)
        ):
            raise AssertionError((values, weights, biases))
        signed_data = Path(signed).read_bytes()
        if signed_data[10:18] != struct.pack("<d", -0.0):
            raise AssertionError("saved negative zero lost its sign")
        print("independent decoder, numerical limits and resumed training checks passed")


if __name__ == "__main__":
    main()
