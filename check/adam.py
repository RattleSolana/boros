#!/usr/bin/env python3
"""Check unproved compiled Adam against an independent scalar reference."""

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

from toolchain import build

SOURCE = r"""
#![dialect(Rust)]
use nn::{Adam, Tensor};
use kernel::adam_step;
fn main() {
    let p = Tensor::cpu(&[1.0, -2.0], 1, 2);
    assert!(Adam::try_new(Tensor::cpu(&[1.0], 1, 1), -1.0, 0.9, 0.99, 1e-8).is_err());
    assert!(Adam::try_new(Tensor::cpu(&[1.0], 1, 1), 0.01, 1.0, 0.99, 1e-8).is_err());
    assert!(Adam::try_new(Tensor::cpu(&[1.0], 1, 1), 0.01, 0.9, 0.99, 0.0).is_err());
    let mut adam = Adam::try_new(p, 0.01, 0.9, 0.99, 1e-8).unwrap();
    let wrong = Tensor::cpu(&[0.0], 1, 1);
    assert!(adam.try_step(&wrong).is_err());
    let huge = Tensor::cpu(&[1.6069380442589903e60, 0.0], 1, 2);
    assert!(adam.try_step(&huge).is_err());
    assert!(adam.step_count() == 0 && adam.parameter().values()[0] == 1.0);
    assert!(adam.first_moment()[0] == 0.0 && adam.second_moment()[0] == 0.0);
    for i in 0..1000 {
        let grad = if i % 2 == 0 { 0.5 } else { -0.25 };
        let gradient = Tensor::cpu(&[grad, -grad], 1, 2);
        let (reference, reference_m, reference_v) = adam_step(adam.parameter().values(), adam.first_moment(), adam.second_moment(), gradient.values(), 0.01, 0.9, 0.99, 1e-8, i + 1);
        adam.try_step(&gradient).unwrap();
        for j in 0..2 {
            assert!(reference[j].to_bits() == adam.parameter().values()[j].to_bits());
            assert!(reference_m[j].to_bits() == adam.first_moment()[j].to_bits());
            assert!(reference_v[j].to_bits() == adam.second_moment()[j].to_bits());
        }
        println!("{} {} {} {} {} {} {}", adam.step_count(), adam.parameter().values()[0], adam.first_moment()[0], adam.second_moment()[0], adam.parameter().values()[1], adam.first_moment()[1], adam.second_moment()[1]);
    }
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="boros-adam-") as tmp:
        tmp = Path(tmp)
        source = tmp / "main.rt"
        source.write_text(SOURCE)
        binary = tmp / "adam"
        build(args.rattle_repo, binary, "adam_check", source)
        lines = subprocess.run(
            [str(binary)], check=True, capture_output=True, text=True
        ).stdout.splitlines()
    assert len(lines) == 1000
    params, moments, variances, pow1, pow2 = [1.0, -2.0], [0.0, 0.0], [0.0, 0.0], 1.0, 1.0
    for i, line in enumerate(lines):
        step, *got = line.split()
        assert int(step) == i + 1
        g = 0.5 if i % 2 == 0 else -0.25
        pow1, pow2 = pow1 * 0.9, pow2 * 0.99
        for j, grad in enumerate((g, -g)):
            moments[j] = 0.9 * moments[j] + (1.0 - 0.9) * grad
            variances[j] = 0.99 * variances[j] + (1.0 - 0.99) * (grad * grad)
            params[j] = params[j] - 0.01 * (
                (moments[j] / (1.0 - pow1)) / (math.sqrt(variances[j] / (1.0 - pow2)) + 1e-8)
            )
            for actual, expected in zip(
                map(float, got[3 * j : 3 * j + 3]), (params[j], moments[j], variances[j])
            ):
                assert math.isclose(actual, expected, rel_tol=1e-14, abs_tol=1e-14), (
                    i,
                    actual,
                    expected,
                )
    print("1000 two-element Adam steps and atomic rejection passed")


if __name__ == "__main__":
    main()
