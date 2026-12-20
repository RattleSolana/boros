#!/usr/bin/env python3
"""Exercise recoverable Linear errors in compiled, unproved x86 code."""

import tensor_bounds

CASES = {
    "checked_products": (
        """
let a = Tensor::try_cpu(&[1.0, -2.0], 1, 2).unwrap();
let b = Tensor::try_cpu(&[3.0, 4.0], 2, 1).unwrap();
assert!(a.try_dot(&b).unwrap() == -5.0);
assert!(a.try_matmul(&b).unwrap().values()[0] == -5.0);
let two = Tensor::try_cpu(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
assert!(two.try_dot(&two).is_err());
assert!(a.try_matmul(&a).is_err());
let huge = Tensor::try_cpu(&[3.273390607896142e150], 1, 1).unwrap();
assert!(huge.try_matmul(&huge).is_err());
assert!(Tensor::try_cpu(&[], usize::MAX, 2).is_err());
assert!(Tensor::try_cpu(&[0.0; 65], 65, 1).is_err());
assert!(linalg::checked_matrix(&[], usize::MAX, 2).is_none());
assert!(linalg::checked_matmul(&[], &[], 1, usize::MAX, 2).is_none());
assert!(linalg::checked_matmul(&[1.0], &[], 1, 1, 1).is_none());
assert!(linalg::checked_dot(&[1.0], &[]).is_none());
assert!(linalg::checked_dot(&[1.0; 65], &[1.0; 65]).unwrap() == 65.0);
assert!(linalg::checked_dot(&[1.0; 4096], &[1.0; 4096]).unwrap() == 4096.0);
assert!(linalg::checked_dot(&[0.0; 4097], &[0.0; 4097]).is_none());
assert!(linalg::checked_matrix(&[], 4097, 0).is_none());
assert!(linalg::checked_matmul_lanes(&[], &[], 0, 4097, 0).is_none());
assert!(linalg::checked_matrix(&[f64::NAN], 1, 1).is_none());
assert!(linalg::checked_dot(&[1.0], &[f64::INFINITY]).is_none());
assert!(linalg::checked_matmul(&[f64::NAN], &[1.0], 1, 1, 1).is_none());
assert!(linalg::checked_matmul(&[1.0], &[-1.0e155], 1, 1, 1).is_none());
""",
        True,
    ),
    "recoverable_errors": (
        """
match Tensor::try_cpu(&[1.0], 2, 2) { Err(ModelError::Shape) => (), _ => panic!("expected shape error") }
match Tensor::try_cpu(&[f64::NAN], 1, 1) { Err(ModelError::NumericalDomain) => (), _ => panic!("expected domain error") }
let w = Tensor::try_cpu(&[0.0], 1, 1).unwrap();
let b = Tensor::try_cpu(&[0.0], 1, 1).unwrap();
let layer = Linear::try_new(w, b).unwrap();
let bad_shape = Tensor::try_cpu(&[1.0, 2.0], 1, 2).unwrap();
assert!(layer.try_forward(&bad_shape).is_err());
let x = Tensor::try_cpu(&[1.0], 1, 1).unwrap();
assert!(layer.try_step(&x, &x, f64::NAN).is_err());
let big = Tensor::try_cpu(&[1.0e100], 1, 1).unwrap();
assert!(layer.try_step(&big, &x, 0.1).is_err());
let next = layer.try_step(&x, &x, 0.1).unwrap();
assert!(next.try_forward(&x).is_ok());
""",
        True,
    ),
}
if __name__ == "__main__":
    tensor_bounds.run_cases(
        tensor_bounds.rattle_arg(), CASES, tensor_bounds.WRITTEN_HELPERS + "\nuse nn::ModelError;\n"
    )
