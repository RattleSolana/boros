#!/usr/bin/env python3
"""Exercise recoverable model boundaries with compiled unproved x86 code."""

import tensor_bounds

HELPERS = """
use nn::Mlp;
fn identity(_p: &[f64], x: &[f64]) -> Vec<f64> { x.to_vec() }
fn bad_second(_p: &[f64], _x: &[f64], _u: &[f64]) -> (Vec<f64>, Vec<f64>) { (vec![], vec![0.0]) }
fn one_grad(_p: &[f64], _x: &[f64], _u: &[f64]) -> (Vec<f64>, Vec<f64>) { (vec![1.0], vec![0.0]) }
fn param_output(p: &[f64], _x: &[f64]) -> Vec<f64> { vec![p[0]] }
fn nan_output(_p: &[f64], _x: &[f64]) -> Vec<f64> { vec![f64::NAN] }
fn nan_back(_p: &[f64], _x: &[f64], _u: &[f64]) -> (Vec<f64>, Vec<f64>) { (vec![1.0], vec![f64::NAN]) }
"""
CASES = {
    "checked_ops": (
        """
let a = Tensor::try_cpu(&[1.0], 1, 1).unwrap();
let b = Tensor::try_cpu(&[2.0], 1, 1).unwrap();
assert!(a.try_add(&b).unwrap().values()[0] == 3.0);
let big = Tensor::try_cpu(&[3.273390607896142e150], 1, 1).unwrap();
assert!(big.try_mul(&big).is_err());
assert!(a.try_sgd(&b, f64::NAN).is_err());
assert!(a.try_sgd(&b, -0.1).is_err());
assert!(a.try_sgd(&b, 0.0).unwrap().values()[0] == 1.0);
let empty = Tensor::try_cpu(&[], 0, 0).unwrap();
assert!(empty.try_matmul(&empty).unwrap().values().len() == 0);
""",
        True,
    ),
    "staged_written": (
        """
let mut layers = [Written::new(vec![7.0], identity, bad_second), Written::new(vec![1.0], param_output, one_grad)];
assert!(Written::try_step_list(&mut layers, &[0.0], &[0.0], 0.1).is_err());
assert!(Written::forward_all(&layers, &[0.0])[0] == 1.0);
assert!(layers[0].params()[0] == 7.0 && layers[1].params()[0] == 1.0);
let mut broken = [Written::new(vec![4.0], identity, one_grad), Written::new(vec![8.0], identity, nan_back)];
assert!(Written::try_step_list(&mut broken, &[0.0], &[0.0], 0.1).is_err());
assert!(broken[0].params()[0] == 4.0 && broken[1].params()[0] == 8.0);
assert!(Written::try_new(vec![], identity, one_grad).is_err());
let bad = Written::try_new(vec![1.0], nan_output, one_grad).unwrap();
assert!(Written::try_forward_all(&[bad], &[0.0]).is_err());
let mut ok = [Written::try_new(vec![1.0], identity, one_grad).unwrap(),
              Written::try_new(vec![2.0], identity, one_grad).unwrap()];
Written::try_step_list(&mut ok, &[2.0], &[0.0], 0.25).unwrap();
assert!(ok[0].params()[0] == 0.75 && ok[1].params()[0] == 1.75);
""",
        True,
    ),
    "mlp_and_norm_errors": (
        """
let z = || Tensor::cpu(&[0.0], 1, 1);
let one = || Tensor::cpu(&[1.0], 1, 1);
let first = Linear::new(z(), z());
let second = Linear::new(z(), z());
let net = Mlp::try_new(first, second).unwrap();
let wrong = Tensor::cpu(&[1.0, 1.0], 1, 2);
assert!(net.try_forward(&wrong).is_err());
assert!(net.try_step(&one(), &wrong, 0.1).is_err());
assert!(net.try_step(&one(), &one(), f64::NAN).is_err());
assert!(net.try_step(&one(), &one(), -0.01).is_err());
let norm = LayerNorm::try_new(one(), z(), 1.0).unwrap();
assert!(norm.try_forward(&wrong).is_err());
assert!(norm.try_step(&one(), &wrong, 0.1).is_err());
assert!(norm.try_step(&one(), &one(), f64::NAN).is_err());
assert!(norm.try_step(&one(), &one(), -0.01).is_err());
assert!(LayerNorm::try_new(one(), z(), f64::NAN).is_err());
let huge = Tensor::cpu(&[1.461501637330903e48], 1, 1);
assert!(norm.try_step(&one(), &huge, 1.0).is_err());
""",
        True,
    ),
    "linear_repeat_domain": (
        """
let w = Tensor::try_cpu(&[1.6069380442589903e60], 1, 1).unwrap();
let b = Tensor::try_cpu(&[0.0], 1, 1).unwrap();
let layer = Linear::try_new(w, b).unwrap();
let x = Tensor::try_cpu(&[1.0], 1, 1).unwrap();
let y = Tensor::try_cpu(&[-1.6069380442589903e60], 1, 1).unwrap();
assert!(layer.try_step(&x, &y, 1.0).is_err());
assert!(layer.try_step(&x, &y, -0.1).is_err());
assert!(layer.weight().values()[0] == 1.6069380442589903e60);
""",
        True,
    ),
    "zero_shapes": (
        """
let w = Tensor::try_cpu(&[], 0, 2).unwrap();
let b = Tensor::try_cpu(&[2.0, 3.0], 1, 2).unwrap();
let layer = Linear::try_new(w, b).unwrap();
let x = Tensor::try_cpu(&[], 2, 0).unwrap();
let pred = layer.try_forward(&x).unwrap();
assert!(pred.rows() == 2 && pred.cols() == 2 && pred.values()[3] == 3.0);
let y = Tensor::try_cpu(&[0.0, 0.0, 0.0, 0.0], 2, 2).unwrap();
let updated = layer.try_step(&x, &y, 0.125).unwrap();
assert!(updated.bias().values()[0] == 1.0 && updated.bias().values()[1] == 1.5);
let no_rows = Tensor::try_cpu(&[], 0, 0).unwrap();
let no_targets = Tensor::try_cpu(&[], 0, 2).unwrap();
let same = updated.try_step(&no_rows, &no_targets, 0.1).unwrap();
assert!(same.bias().values()[0] == 1.0 && same.bias().values()[1] == 1.5);
let zero = Tensor::try_cpu(&[], 1, 0).unwrap();
let no_bias = Tensor::try_cpu(&[], 1, 0).unwrap();
assert!(Linear::try_new(zero, no_bias).is_err());
""",
        True,
    ),
}
if __name__ == "__main__":
    tensor_bounds.run_cases(tensor_bounds.rattle_arg(), CASES, HELPERS)
