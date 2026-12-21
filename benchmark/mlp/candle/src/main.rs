// SPDX-License-Identifier: Apache-2.0
//! Standalone CPU Candle benchmark. A request trains fresh variables on a resident batch.

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::time::Instant;

use candle_core::{Device, Result, Tensor, Var};
use candle_nn::{Linear, Module, Optimizer, SGD, loss};

struct Job {
    features: Tensor,
    targets: Tensor,
    hidden: usize,
    steps: usize,
    rate: f64,
    initial: Vec<f64>,
}

fn take<const N: usize>(data: &mut &[u8]) -> Result<[u8; N]> {
    let mut value = [0; N];
    data.read_exact(&mut value)?;
    Ok(value)
}

fn dimension(data: &mut &[u8]) -> Result<usize> {
    let value = usize::from(u16::from_le_bytes(take(data)?));
    if !(1..=4096).contains(&value) {
        candle_core::bail!("invalid fixture dimension {value}");
    }
    Ok(value)
}

impl Job {
    fn decode(mut data: &[u8]) -> Result<Self> {
        if &take(&mut data)? != b"MLP1" {
            candle_core::bail!("wrong fixture format");
        }
        let rows = dimension(&mut data)?;
        let inputs = dimension(&mut data)?;
        let hidden = dimension(&mut data)?;
        let outputs = dimension(&mut data)?;
        let steps = dimension(&mut data)?;
        let rate = f64::from_le_bytes(take(&mut data)?);
        let parameters = (inputs + 1) * hidden + (hidden + 1) * outputs;
        let count = rows * (inputs + outputs) + parameters;
        if !rate.is_finite() || rate <= 0. || data.len() != count * 8 {
            candle_core::bail!("invalid learning rate or payload size");
        }

        let values: Vec<_> = data
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect();
        if values.iter().any(|x| !x.is_finite()) {
            candle_core::bail!("non-finite fixture");
        }
        let (x, rest) = values.split_at(rows * inputs);
        let (y, params) = rest.split_at(rows * outputs);
        Ok(Self {
            features: Tensor::from_slice(x, (rows, inputs), &Device::Cpu)?,
            targets: Tensor::from_slice(y, (rows, outputs), &Device::Cpu)?,
            hidden,
            steps,
            rate,
            initial: params.to_vec(),
        })
    }
}

struct Model {
    first: Linear,
    last: Linear,
    optimizer: SGD,
}

fn layer(data: &[f64], inputs: usize, outputs: usize, optimizer: &mut SGD) -> Result<Linear> {
    let (weights, bias) = data.split_at(inputs * outputs);
    let weight = Var::from_slice(weights, (outputs, inputs), &Device::Cpu)?;
    let bias = Var::from_slice(bias, outputs, &Device::Cpu)?;
    optimizer.push(&weight);
    optimizer.push(&bias);
    Ok(Linear::new(weight.into_inner(), Some(bias.into_inner())))
}

impl Model {
    fn new(job: &Job) -> Result<Self> {
        let (_, inputs) = job.features.dims2()?;
        let (_, outputs) = job.targets.dims2()?;
        let (a, b) = job.initial.split_at((inputs + 1) * job.hidden);
        let mut optimizer = SGD::empty(job.rate)?;
        let first = layer(a, inputs, job.hidden, &mut optimizer)?;
        let last = layer(b, job.hidden, outputs, &mut optimizer)?;
        Ok(Self {
            first,
            last,
            optimizer,
        })
    }

    fn train(&mut self, job: &Job) -> Result<Vec<f64>> {
        let mut losses = Vec::with_capacity(job.steps);
        for _ in 0..job.steps {
            let hidden = self.first.forward(&job.features)?.relu()?;
            let prediction = self.last.forward(&hidden)?;
            let objective = loss::mse(&prediction, &job.targets)?;
            self.optimizer.backward_step(&objective)?;
            losses.push(objective.to_scalar::<f64>()?);
        }
        Ok(losses)
    }

    fn parameters(&self) -> Result<Vec<f64>> {
        let mut values = Vec::new();
        for layer in [&self.first, &self.last] {
            values.extend(layer.weight().flatten_all()?.to_vec1::<f64>()?);
            if let Some(bias) = layer.bias() {
                values.extend(bias.to_vec1::<f64>()?);
            }
        }
        Ok(values)
    }
}

fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        candle_core::bail!("use a release build for measurement");
    }
    if candle_core::utils::get_num_threads() != 1 {
        candle_core::bail!("set RAYON_NUM_THREADS=1");
    }
    let Some(path) = env::args_os().nth(1) else {
        candle_core::bail!("pass the path of the binary MLP fixture");
    };
    let job = Job::decode(&fs::read(path)?)?;
    let mut output = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        if line? != "train" {
            candle_core::bail!("expected a train request");
        }
        let mut model = Model::new(&job)?;
        let start = Instant::now();
        let losses = model.train(black_box(&job))?;
        let elapsed = start.elapsed().as_nanos();

        output.write_all(&elapsed.to_le_bytes())?;
        for value in losses.into_iter().chain(model.parameters()?) {
            output.write_all(&value.to_le_bytes())?;
        }
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(weight: f64) -> Vec<u8> {
        let mut raw = b"MLP1".to_vec();
        for _ in 0..5 {
            raw.extend(1u16.to_le_bytes());
        }
        for value in [0.125, 2., 1., weight, 0.25, 1.5, 0.125] {
            raw.extend(value.to_le_bytes());
        }
        raw
    }

    #[test]
    fn one_step_updates_weights_and_biases() -> Result<()> {
        let job = Job::decode(&example(0.5))?;
        let mut model = Model::new(&job)?;
        assert_eq!(model.parameters()?, job.initial);
        assert_eq!(model.train(&job)?, [1.]);
        assert_eq!(model.parameters()?, [-0.25, -0.125, 1.1875, -0.125]);
        Ok(())
    }

    #[test]
    fn inactive_relu_only_updates_output_bias() -> Result<()> {
        let job = Job::decode(&example(-0.5))?;
        let mut model = Model::new(&job)?;
        assert_eq!(model.train(&job)?, [0.765625]);
        assert_eq!(model.parameters()?, [-0.5, 0.25, 1.5, 0.34375]);
        Ok(())
    }

    #[test]
    fn malformed_fixtures_are_rejected() {
        let raw = example(0.5);
        for n in 0..raw.len() {
            assert!(Job::decode(&raw[..n]).is_err(), "accepted {n} bytes");
        }
        assert!(Job::decode(&example(f64::NAN)).is_err());
    }
}
