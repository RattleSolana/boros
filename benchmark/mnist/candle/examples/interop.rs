// SPDX-License-Identifier: Apache-2.0
//! Read Boros SafeTensors, execute an independent shared-weight step,
//! then send every gradient and updated parameter back to the caller.

use std::collections::HashMap;
use std::env;
use std::path::Path;

use candle_core::{Device, Error, Result, Tensor, Var, safetensors};
use candle_nn::{Linear, Module, Optimizer, SGD, loss};

type Weights = HashMap<String, Tensor>;

fn lookup<'a>(values: &'a Weights, name: &str) -> Result<&'a Tensor> {
    values
        .get(name)
        .ok_or_else(|| Error::Msg(format!("missing {name}")))
}

fn variable(values: &Weights, name: &str, params: &mut Vec<(String, Var)>) -> Result<Tensor> {
    let var = Var::from_tensor(lookup(values, name)?)?;
    params.push((name.to_owned(), var.clone()));
    Ok(var.into_inner())
}

fn layer(values: &Weights, name: &str, params: &mut Vec<(String, Var)>) -> Result<Linear> {
    let weight = variable(values, &format!("{name}.weight"), params)?;
    let bias = variable(values, &format!("{name}.bias"), params)?;
    Ok(Linear::new(weight, Some(bias)))
}

fn run(values: &Weights) -> Result<Weights> {
    let mut params = Vec::new();
    let first = layer(values, "project", &mut params)?;
    let shared = layer(values, "shared", &mut params)?;
    let last = layer(values, "head", &mut params)?;
    let x = Var::from_tensor(lookup(values, "input")?)?;
    let h = first.forward(&x)?.tanh()?;
    let z = shared.forward(&h)?.tanh()?;
    let scores = last.forward(&(&h + shared.forward(&z)?.tanh()?)?)?;
    let objective = loss::mse(&scores, lookup(values, "target")?)?;
    let grads = objective.backward()?;
    let mut result = HashMap::from([
        ("scores".to_owned(), scores),
        ("loss".to_owned(), objective),
    ]);
    let mut record = |name: &str, v: &Var| -> Result<()> {
        let gradient = grads
            .get(v)
            .ok_or_else(|| Error::Msg(format!("missing gradient for {name}")))?;
        result.insert(format!("grad.{name}"), gradient.contiguous()?);
        Ok(())
    };
    record("input", &x)?;
    for (name, v) in &params {
        record(name, v)?;
    }
    let mut optimizer = SGD::new(params.iter().map(|(_, v)| v.clone()).collect(), 0.025)?;
    optimizer.step(&grads)?;
    for (name, v) in params {
        result.insert(name, v.into_inner());
    }
    Ok(result)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [input, output] = args.as_slice() else {
        candle_core::bail!("usage: interop INITIAL.safetensors NEW.safetensors");
    };
    if Path::new(output).try_exists()? {
        candle_core::bail!("choose a new output file");
    }
    let values = safetensors::load(input, &Device::Cpu)?;
    safetensors::save(&run(&values)?, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_parameters_are_reported() {
        let err = run(&HashMap::new()).unwrap_err();
        assert!(err.to_string().contains("project.weight"));
    }

    #[test]
    fn gradients_handled_even_at_zero() -> Result<()> {
        let mut values = HashMap::new();
        for name in ["project", "shared", "head"] {
            let w = Tensor::new(&[[0.0_f64]], &Device::Cpu)?;
            let b = Tensor::new(&[0.0_f64], &Device::Cpu)?;
            values.insert(format!("{name}.weight"), w);
            values.insert(format!("{name}.bias"), b);
        }
        values.insert("input".to_owned(), Tensor::new(&[[1.0_f64]], &Device::Cpu)?);
        values.insert(
            "target".to_owned(),
            Tensor::new(&[[2.0_f64]], &Device::Cpu)?,
        );
        let result = run(&values)?;
        assert_eq!(result["loss"].to_scalar::<f64>()?, 4.0);
        assert_eq!(result["grad.head.bias"].to_vec1::<f64>()?, [-4.0]);
        assert_eq!(result["head.bias"].to_vec1::<f64>()?, [0.1]);
        Ok(())
    }
}
