// SPDX-License-Identifier: Apache-2.0
//! Single-threaded Candle CPU reference for one shuffled epoch of dense MNIST.

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use candle_core::{Device, Result, Tensor, Var};
use candle_nn::{Linear, Module, Optimizer, SGD, loss};

const INPUTS: usize = 784;
const HIDDEN: usize = 128;
const OUTPUTS: usize = 10;
const ROWS: usize = 60_000;
const BATCH: usize = 128;
const PARAMETERS: usize = (INPUTS + 1) * HIDDEN + (HIDDEN + 1) * OUTPUTS;
const RATE: f64 = 0.1;

struct Epoch {
    features: Tensor,
    labels: Tensor,
    order: Vec<Tensor>,
    initial: Vec<f64>,
}

fn decode_order(bytes: &[u8], rows: usize) -> Result<Vec<u32>> {
    if bytes.len() != 2 * rows {
        candle_core::bail!("wrong permutation length for {rows} observations");
    }
    let mut seen = vec![false; rows];
    let mut out = Vec::with_capacity(rows);
    for &pair in bytes.as_chunks::<2>().0 {
        let index = u16::from_le_bytes(pair);
        let slot = usize::from(index);
        if slot >= rows || seen[slot] {
            candle_core::bail!("invalid permutation entry {index}");
        }
        seen[slot] = true;
        out.push(u32::from(index));
    }
    Ok(out)
}

impl Epoch {
    fn read(root: &Path) -> Result<Self> {
        let pixels = fs::read(root.join("images.u8"))?;
        let targets = fs::read(root.join("labels.u8"))?;
        let params = fs::read(root.join("initial.f64"))?;
        if pixels.len() != ROWS * INPUTS || targets.len() != ROWS || params.len() != PARAMETERS * 8
        {
            candle_core::bail!("incorrect MNIST fixture sizes");
        }
        if targets.iter().any(|&v| usize::from(v) >= OUTPUTS) {
            candle_core::bail!("invalid class");
        }
        let ids = decode_order(&fs::read(root.join("order.u16"))?, ROWS)?;
        let order = ids
            .chunks(BATCH)
            .map(|part| Tensor::from_slice(part, part.len(), &Device::Cpu))
            .collect::<Result<Vec<_>>>()?;
        let x: Vec<_> = pixels.into_iter().map(|v| f64::from(v) / 255.).collect();
        let y: Vec<_> = targets.into_iter().map(u32::from).collect();
        let initial = params
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect();
        Ok(Self {
            features: Tensor::from_vec(x, (ROWS, INPUTS), &Device::Cpu)?,
            labels: Tensor::from_vec(y, ROWS, &Device::Cpu)?,
            order,
            initial,
        })
    }
}

struct Classifier {
    first: Linear,
    last: Linear,
    optimizer: SGD,
}

fn layer(values: &[f64], inputs: usize, outputs: usize, optimizer: &mut SGD) -> Result<Linear> {
    let (weights, bias) = values.split_at(inputs * outputs);
    let w = Tensor::from_slice(weights, (inputs, outputs), &Device::Cpu)?;
    let w = Var::from_tensor(&w.t()?.contiguous()?)?;
    let b = Var::from_slice(bias, outputs, &Device::Cpu)?;
    optimizer.push(&w);
    optimizer.push(&b);
    Ok(Linear::new(w.into_inner(), Some(b.into_inner())))
}

impl Classifier {
    fn new(initial: &[f64]) -> Result<Self> {
        if initial.len() != PARAMETERS || initial.iter().any(|v| !v.is_finite()) {
            candle_core::bail!("invalid initial parameters");
        }
        let (hidden, output) = initial.split_at((INPUTS + 1) * HIDDEN);
        let mut optimizer = SGD::empty(RATE)?;
        let first = layer(hidden, INPUTS, HIDDEN, &mut optimizer)?;
        let last = layer(output, HIDDEN, OUTPUTS, &mut optimizer)?;
        Ok(Self {
            first,
            last,
            optimizer,
        })
    }

    fn train(&mut self, epoch: &Epoch) -> Result<()> {
        for ids in &epoch.order {
            let x = epoch.features.index_select(ids, 0)?;
            let y = epoch.labels.index_select(ids, 0)?;
            let hidden = self.first.forward(&x)?.relu()?;
            let logits = self.last.forward(&hidden)?;
            self.optimizer
                .backward_step(&loss::cross_entropy(&logits, &y)?)?;
        }
        Ok(())
    }

    fn parameters(&self) -> Result<Vec<f64>> {
        let mut values = Vec::with_capacity(PARAMETERS);
        for layer in [&self.first, &self.last] {
            values.extend(
                layer
                    .weight()
                    .t()?
                    .contiguous()?
                    .flatten_all()?
                    .to_vec1::<f64>()?,
            );
            if let Some(bias) = layer.bias() {
                values.extend(bias.to_vec1::<f64>()?);
            }
        }
        Ok(values)
    }
}

fn main() -> Result<()> {
    let Some(root) = env::args_os().nth(1) else {
        candle_core::bail!("pass the path of the MNIST fixture directory");
    };
    let epoch = Epoch::read(Path::new(&root))?;
    let mut output = BufWriter::new(io::stdout().lock());
    // Reuse one process, with immutable inputs and fresh variables per measured run.
    for line in io::stdin().lock().lines() {
        if line? != "epoch" {
            candle_core::bail!("expected an epoch request");
        }
        let mut model = Classifier::new(&epoch.initial)?;
        let start = Instant::now();
        model.train(black_box(&epoch))?;
        let elapsed = start.elapsed().as_nanos();
        output.write_all(&elapsed.to_le_bytes())?;
        for value in model.parameters()? {
            output.write_all(&value.to_le_bytes())?;
        }
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_is_a_bijection() -> Result<()> {
        assert_eq!(decode_order(&[1, 0, 0, 0], 2)?, vec![1, 0]);
        assert!(decode_order(&[0, 0, 0, 0], 2).is_err());
        assert!(decode_order(&[0, 0, 2, 0], 2).is_err());
        assert!(decode_order(&[0], 1).is_err());
        Ok(())
    }

    #[test]
    fn orientation_is_preserved_and_bias_is_trained() -> Result<()> {
        let initial: Vec<_> = (0..PARAMETERS).map(|i| (i % 11) as f64 / 1024.).collect();
        assert_eq!(Classifier::new(&initial)?.parameters()?, initial);
        let mut model = Classifier::new(&vec![0.; PARAMETERS])?;
        let data = Epoch {
            features: Tensor::from_vec(vec![0.0; INPUTS], (1, INPUTS), &Device::Cpu)?,
            labels: Tensor::from_slice(&[0u32], 1, &Device::Cpu)?,
            order: vec![Tensor::from_slice(&[0u32], 1, &Device::Cpu)?],
            initial: Vec::new(),
        };
        model.train(&data)?;
        let result = model.parameters()?;
        let bias = &result[PARAMETERS - OUTPUTS..];
        assert!(
            (bias[0] - 0.09).abs() < 1e-13,
            "expected 0.09, got {bias:?}"
        );
        assert!(
            (bias[1] + 0.01).abs() < 1e-13,
            "expected -0.01, got {bias:?}"
        );
        Ok(())
    }
}
