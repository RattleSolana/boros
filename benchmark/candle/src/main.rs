// SPDX-License-Identifier: Apache-2.0
//! Single-thread CPU workloads for the shared comparison harness.
use std::hint::black_box;
use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor, Var};

const SHAPES: [(usize, usize, usize, usize); 3] =
    [(13, 17, 11, 100), (32, 32, 32, 40), (64, 64, 64, 10)];
const W: [f64; 6] = [0.125, -0.25, 0.375, 0.5, -0.125, 0.25];
const B: [f64; 2] = [0.0625, -0.125];
const RATE: f64 = 0.001;
const STEPS: usize = 20;
const RUNS: usize = 20;
const WARMUPS: usize = 10;

fn inputs(rows: usize, cols: usize, period: usize) -> Result<Tensor> {
    let values: Vec<_> = (0..rows * cols)
        .map(|i| ((i % period) as f64 - (period / 2) as f64) / 8.0)
        .collect();
    Tensor::from_vec(values, (rows, cols), &Device::Cpu)
}

fn print_elements(tensor: &Tensor) -> Result<()> {
    for v in tensor.flatten_all()?.to_vec1::<f64>()? {
        println!("{v}");
    }
    Ok(())
}

fn time_product(m: usize, k: usize, n: usize, mut reps: usize) -> Result<()> {
    let a = inputs(m, k, 19)?;
    let b = inputs(k, n, 13)?;
    let mut output = a.matmul(&b)?;
    for _ in 1..WARMUPS {
        output = black_box(a.matmul(&b)?);
    }
    let ns = loop {
        let start = Instant::now();
        for _ in 0..reps {
            output = black_box(a.matmul(&b)?);
        }
        let elapsed = start.elapsed().as_nanos();
        if elapsed >= 50_000_000 {
            break elapsed;
        }
        let Some(next_reps) = reps.checked_mul(2) else {
            candle_core::bail!("repetition count overflow");
        };
        reps = next_reps;
    };
    println!("MAT {m} {k} {n} {reps} {ns}");
    print_elements(&output)
}

fn initial(k: usize, n: usize) -> Result<(Tensor, Tensor)> {
    if (k, n) == (16, 8) {
        return Ok((
            Tensor::zeros((k, n), DType::F64, &Device::Cpu)?,
            Tensor::zeros((1, n), DType::F64, &Device::Cpu)?,
        ));
    }
    Ok((
        Tensor::from_slice(&W, (3, 2), &Device::Cpu)?,
        Tensor::from_slice(&B, (1, 2), &Device::Cpu)?,
    ))
}

fn manual(x: &Tensor, y: &Tensor) -> Result<(Tensor, Tensor)> {
    let (mut w, mut b) = initial(x.dim(1)?, y.dim(1)?)?;
    for _ in 0..STEPS {
        let residual = (x.matmul(&w)?.broadcast_add(&b)? - y)?;
        let dw = (x.t()?.matmul(&residual)? * 2.0)?;
        let db = (residual.sum_keepdim(0)? * 2.0)?;
        w = (w - (dw * RATE)?)?;
        b = (b - (db * RATE)?)?;
    }
    Ok((w, b))
}

fn autograd(x: &Tensor, y: &Tensor) -> Result<(Tensor, Tensor)> {
    let (w, b) = initial(x.dim(1)?, y.dim(1)?)?;
    let w = Var::from_tensor(&w)?;
    let b = Var::from_tensor(&b)?;
    for _ in 0..STEPS {
        let residual = (x.matmul(&w)?.broadcast_add(&b)? - y)?;
        let gradients = residual.sqr()?.sum_all()?.backward()?;
        let Some(dw) = gradients.get(&w) else {
            candle_core::bail!("missing weight gradient")
        };
        let Some(db) = gradients.get(&b) else {
            candle_core::bail!("missing bias gradient")
        };
        w.set(&(&*w - (dw * RATE)?)?)?;
        b.set(&(&*b - (db * RATE)?)?)?;
    }
    Ok((w.as_detached_tensor(), b.as_detached_tensor()))
}

fn time_training(
    tag: &str,
    (m, k, n): (usize, usize, usize),
    train: impl Fn() -> Result<(Tensor, Tensor)>,
) -> Result<()> {
    let mut model = train()?;
    for _ in 1..WARMUPS {
        model = black_box(train()?);
    }
    let mut reps = RUNS;
    let ns = loop {
        let start = Instant::now();
        for _ in 0..reps {
            model = black_box(train()?);
        }
        let elapsed = start.elapsed().as_nanos();
        if elapsed >= 50_000_000 {
            break elapsed;
        }
        let Some(next_reps) = reps.checked_mul(2) else {
            candle_core::bail!("repetition count overflow");
        };
        reps = next_reps;
    };
    println!("{tag} {m} {k} {n} {reps} {ns}");
    print_elements(&model.0)?;
    print_elements(&model.1)
}

fn batch() -> Result<(Tensor, Tensor)> {
    let x = [
        1.0_f64, -2.0, 0.5, 0.25, 1.0, -1.0, -0.5, 0.75, 2.0, 1.25, -0.25, 0.75,
    ];
    let y = [1.0_f64, -1.0, 0.5, 0.25, -0.75, 1.5, 0.125, -0.5];
    Ok((
        Tensor::from_slice(&x, (4, 3), &Device::Cpu)?,
        Tensor::from_slice(&y, (4, 2), &Device::Cpu)?,
    ))
}

fn time_batch(x: &Tensor, y: &Tensor, reverse: bool) -> Result<()> {
    let shape = (x.dim(0)?, x.dim(1)?, y.dim(1)?);
    if reverse {
        time_training("AUTO", shape, || autograd(x, y))?;
        time_training("TRAIN", shape, || manual(x, y))?;
    } else {
        time_training("TRAIN", shape, || manual(x, y))?;
        time_training("AUTO", shape, || autograd(x, y))?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() > 1 || (args.len() == 1 && args[0] != "--reverse") {
        eprintln!("usage: boros-candle-bench [--reverse]");
        std::process::exit(2);
    }
    let reverse = !args.is_empty();
    if reverse {
        let (x, y) = (inputs(32, 16, 19)?, inputs(32, 8, 13)?);
        time_batch(&x, &y, true)?;
        let (x, y) = batch()?;
        time_batch(&x, &y, true)?;
        for &(m, k, n, reps) in SHAPES.iter().rev() {
            time_product(m, k, n, reps)?;
        }
    } else {
        for (m, k, n, reps) in SHAPES {
            time_product(m, k, n, reps)?;
        }
        let (x, y) = batch()?;
        time_batch(&x, &y, false)?;
        let (x, y) = (inputs(32, 16, 19)?, inputs(32, 8, 13)?);
        time_batch(&x, &y, false)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{autograd, batch, initial, inputs, manual};
    use candle_core::{Result, Tensor};

    fn distance(a: &Tensor, b: &Tensor) -> Result<f64> {
        (a - b)?.abs()?.max_all()?.to_scalar()
    }

    #[test]
    fn derivatives_agree_and_training_reduces_loss() -> Result<()> {
        for (x, y) in [batch()?, (inputs(32, 16, 19)?, inputs(32, 8, 13)?)] {
            let (w0, b0) = initial(x.dim(1)?, y.dim(1)?)?;
            let (w, b) = manual(&x, &y)?;
            let (auto_w, auto_b) = autograd(&x, &y)?;
            let dw = distance(&w, &auto_w)?;
            let db = distance(&b, &auto_b)?;
            assert!(dw < 1e-12 && db < 1e-12, "maximum errors {dw} and {db}");
            let loss = |w: &Tensor, b: &Tensor| -> Result<f64> {
                (x.matmul(w)?.broadcast_add(b)? - &y)?
                    .sqr()?
                    .sum_all()?
                    .to_scalar()
            };
            let start = loss(&w0, &b0)?;
            let end = loss(&w, &b)?;
            assert!(end < start, "loss went from {start} to {end}");
        }
        Ok(())
    }
}
