#!/usr/bin/env python3
"""Compile and exercise Tensor's numerical guards on x86 Linux (unproved)."""

import argparse
import signal
import subprocess
import tempfile
from pathlib import Path

from toolchain import build

ROOT = Path(__file__).resolve().parent.parent
BOUND = "3.273390607896142e150"  # exactly 2^500 as binary64
CASES = {
    # A single nonzero or nonfinite value visits every vector lane and scalar tail.
    # Empty slices succeed even for limits which would reject every element.
    "simd_bounds": (
        f"""
let bound: f64 = {BOUND};
let next = f64::from_bits(0x5f30000000000001); // next binary64 above 2^500
let tiny = f64::from_bits(1);
for n in [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 16, 17, 31, 32, 63, 64, 65] {{
    let mut v = vec![-0.0; n];
    for limit in [-1.0, -0.0, tiny, 1.0, bound, f64::INFINITY, f64::NAN] {{
        assert!(linalg::bounded(&v, limit) == (n == 0 || 0.0 <= limit));
        for i in 0..n {{
            for x in [-0.0, tiny, -tiny, 1.0, -1.0, bound, -bound, next, -next,
                      f64::INFINITY, -f64::INFINITY, f64::NAN, f64::from_bits(0x7ff0000000000001)] {{
                v[i] = x;
                assert!(linalg::bounded(&v, limit) == (x.abs() <= limit));
            }}
            v[i] = -0.0;
        }}
    }}
}}
""",
        True,
    ),
    "boundary": (f"let a = Tensor::cpu(&[{BOUND}, -{BOUND}], 1, 2); let _b = a.relu();", True),
    "nan": ("let a = Tensor::cpu(&[f64::NAN], 1, 1); let _b = a.relu();", False),
    "infinity": ("let a = Tensor::cpu(&[f64::INFINITY], 1, 1); let _b = a.relu();", False),
    "out_of_range": (f"let a = Tensor::cpu(&[{BOUND} * 2.0], 1, 1); let _b = a.relu();", False),
    "derived": (
        f"let a = Tensor::cpu(&[{BOUND}], 1, 1); let b = a.mul(&a); let _c = b.relu();",
        False,
    ),
    "bad_lr": ("let a = Tensor::cpu(&[1.0], 1, 1); let _b = a.sgd(&a, f64::NAN);", False),
    "bad_linear_input": (
        "let w = Tensor::cpu(&[1.0], 1, 1); let b = Tensor::cpu(&[0.0], 1, 1); let layer = Linear::new(w, b); let x = Tensor::cpu(&[f64::INFINITY], 1, 1); let _y = layer.forward(&x);",
        False,
    ),
    "bad_norm_epsilon": (
        "let g = Tensor::cpu(&[1.0], 1, 1); let b = Tensor::cpu(&[0.0], 1, 1); let _layer = LayerNorm::new(g, b, 0.0);",
        False,
    ),
    "bad_shape": ("let _a = Tensor::cpu(&[1.0], 2, 2);", False),
    "too_wide": ("let _a = Tensor::cpu(&[], 0, 65);", False),
    "mismatched_matmul": (
        "let a = Tensor::cpu(&[1.0, 2.0], 1, 2); let b = Tensor::cpu(&[1.0], 1, 1); let _c = a.matmul(&b);",
        False,
    ),
    "empty_matmul": (
        "let a = Tensor::cpu(&[], 2, 0); let b = Tensor::cpu(&[], 0, 3); let c = a.matmul(&b); assert!(c.values().len() == 6); for x in c.values() { assert!(*x == 0.0); }",
        True,
    ),
    "norm_epsilon_floor": (
        "let g = Tensor::cpu(&[1.0], 1, 1); let b = Tensor::cpu(&[0.0], 1, 1); let _layer = LayerNorm::new(g, b, 9.094947017729282e-13);",
        True,
    ),
    "norm_epsilon_nan": (
        "let g = Tensor::cpu(&[1.0], 1, 1); let b = Tensor::cpu(&[0.0], 1, 1); let _layer = LayerNorm::new(g, b, f64::NAN);",
        False,
    ),
    "written_changed_width": (
        "let mut layers = [Written::new(vec![1.0], expand, good_back)]; Written::step_list(&mut layers, &[2.0], &[0.0, 0.0], 0.1);",
        True,
    ),
    "written_bad_output": (
        "let mut layers = [Written::new(vec![1.0], expand, good_back)]; Written::step_list(&mut layers, &[2.0], &[0.0], 0.1);",
        False,
    ),
    "written_bad_grad": (
        "let mut layers = [Written::new(vec![1.0], expand, bad_grad)]; Written::step_list(&mut layers, &[2.0], &[0.0, 0.0], 0.1);",
        False,
    ),
    "written_bad_next": (
        "let mut layers = [Written::new(vec![1.0], expand, bad_next)]; Written::step_list(&mut layers, &[2.0], &[0.0, 0.0], 0.1);",
        False,
    ),
}

REJECTION = {
    **{
        name: "is_bounded(values, bound)"
        for name in ("nan", "infinity", "out_of_range", "derived", "bad_lr", "bad_linear_input")
    },
    **{
        name: "eps >= EPS_FLOOR && eps <= NARROW"
        for name in ("bad_norm_epsilon", "norm_epsilon_nan")
    },
    "bad_shape": "data.len() == rows * cols",
    "too_wide": "rows <= 64 && cols <= 64",
    "mismatched_matmul": "self.cols == other.rows",
    **{
        name: "result.is_ok()"
        for name in ("written_bad_output", "written_bad_grad", "written_bad_next")
    },
}

WRITTEN_HELPERS = """
fn expand(_p: &[f64], x: &[f64]) -> Vec<f64> { vec![x[0], x[0]] }
fn good_back(_p: &[f64], _x: &[f64], _u: &[f64]) -> (Vec<f64>, Vec<f64>) { (vec![0.0], vec![0.0]) }
fn bad_grad(_p: &[f64], _x: &[f64], _u: &[f64]) -> (Vec<f64>, Vec<f64>) { (vec![0.0, 0.0], vec![0.0]) }
fn bad_next(_p: &[f64], _x: &[f64], _u: &[f64]) -> (Vec<f64>, Vec<f64>) { (vec![0.0], vec![0.0, 0.0]) }
"""


def rattle_arg():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle_repo", type=Path, help="Rattle repository root")
    return parser.parse_args().rattle_repo


def run_cases(repo, cases=CASES, helpers=WRITTEN_HELPERS, mode="baseline"):
    with tempfile.TemporaryDirectory(prefix="boros-tensor-bounds-") as temp:
        temp = Path(temp)
        source = temp / "main.rt"
        arms = "".join(f'"{name}" => {{ {body} }},\n' for name, (body, _) in cases.items())
        source.write_text(
            "#![dialect(Rust)]\nuse nn::{Tensor, Linear, LayerNorm, Written};\n"
            + helpers
            + "\nfn main() {\nlet name = std::env::args().nth(1).unwrap();\nmatch name.as_str() {\n"
            + arms
            + '_ => panic!("unknown test"),\n}\nprintln!("completed");\n}\n'
        )
        binary = temp / "cases"
        build(repo, binary, "bounds_test", source, mode=mode)
        for name, (_, accepted) in cases.items():
            result = subprocess.run([str(binary), name], capture_output=True, text=True)
            if accepted:
                if result.returncode != 0 or "completed" not in result.stdout:
                    raise AssertionError(
                        f"{name} should succeed: {result.returncode}, {result.stdout}, {result.stderr}"
                    )
            elif (
                result.returncode != -signal.SIGILL
                or "completed" in result.stdout
                or "assertion failed: " + REJECTION[name] not in result.stderr
            ):
                raise AssertionError(
                    f"{name} did not hit its expected assertion: {result.returncode}, {result.stdout}, {result.stderr}"
                )
            print(f"{name}: {'accepted' if accepted else 'rejected'}", flush=True)


def main():
    repo = rattle_arg()
    run_cases(repo)
    run_cases(repo, {"optimized_simd_bounds": CASES["simd_bounds"]}, helpers="", mode="optimized")


if __name__ == "__main__":
    main()
