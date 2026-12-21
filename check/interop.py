#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Move actual CPU tensors between Boros, PyTorch and optionally Candle."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import safetensors
from safetensors.torch import load_file, save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boros as b
from boros import safetensors as st
from examples.graph.spirals import SpiralNet


def readers(tmp):
    for i, dtype in enumerate((torch.float64, torch.float32, torch.float16, torch.bfloat16)):
        data = {
            "weight": torch.randn((37, 19)).to(dtype),
            "bias": torch.tensor([-0., 0., 1., -1., 2**-144, 0.3], dtype=dtype),
            "π": torch.tensor(3.25, dtype=dtype),
        }
        src, dst = tmp/f"input-{i}", tmp/f"output-{i}"
        save_file(data, src, metadata={"task": "unicode π"})
        values = st.load_file(src)
        st.save_file(values, dst, metadata={"task": "round trip"})
        back = load_file(dst)
        assert set(back) == set(data)
        for name, expected in data.items():
            assert back[name].dtype == torch.float64
            assert back[name].shape == expected.shape
            assert torch.equal(back[name].view(torch.int64), expected.double().view(torch.int64))
    print(f"SafeTensors {safetensors.__version__}, exact F64/F32/F16/BF16 widening including signed zero")


class TorchSpiral(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.project = torch.nn.Linear(2, 24)
        self.shared = torch.nn.Linear(24, 24)
        self.head = torch.nn.Linear(24, 3)

    def forward(self, x):
        h = self.project(x).tanh()
        z = self.shared(h).tanh()
        return self.head(h + self.shared(z).tanh())


def compare(actual, expected, title):
    assert set(actual) == set(expected)
    peak = 0
    for key, tensor in actual.items():
        ref = expected[key].detach()
        torch.testing.assert_close(tensor, ref, rtol=2e-12, atol=2e-12, msg=lambda err, key=key: f"{key}\n{err}")
        peak = max(peak, (tensor-ref).abs().max().item())
    n = sum(v.numel() for v in actual.values())
    print(f"{title}, {n} values including gradients and SGD state, max |error| {peak:.6g}")


def step(tmp, candle):
    # Start with the default PyTorch float32 layout, then run the same
    # double-precision model in each framework using the widened parameters.
    ref = TorchSpiral().float()
    save_file(ref.state_dict(), tmp/"torch.safetensors")
    model = SpiralNet()
    st.load_model(model, tmp/"torch.safetensors")
    ref.double()
    closed = SpiralNet()
    closed.load_state_dict(model.state_dict())
    x = torch.randn(37, 2, dtype=torch.float64, requires_grad=True)
    y = torch.randn(37, 3, dtype=torch.float64)
    bx = b.tensor(x.detach().tolist(), requires_grad=True)
    by = b.tensor(y.tolist())
    initial = tmp/"boros.safetensors"
    st.save_file(dict(model.state_dict(), input=bx, target=by), initial)

    opt = b.optim.SGD(model.parameters(), lr=.025)
    scores = model(bx)
    scores.retain_grad()
    loss = b.nn.functional.mse_loss(scores, by)
    loss.backward()
    actual = {"scores": scores, "loss": loss, "grad.input": bx.grad}
    actual.update({"grad."+k: v.grad for k, v in model.named_parameters()})
    opt.step()
    actual.update(model.state_dict())
    st.save_file(actual, tmp/"step.safetensors")
    run = b.optim.SGD(closed.parameters(), lr=.025).run(
        b.nn.functional.mse_loss(closed(bx.detach()), by))
    assert run.verify() and run.losses == (loss.item(),)
    for name, value in model.state_dict().items():
        assert closed.state_dict()[name]._node.read() == value._node.read()
    print("Closed training reproduced every parameter byte and the loss")

    r = ref(x)
    error = torch.nn.functional.mse_loss(r, y)
    error.backward()
    torch.optim.SGD(ref.parameters(), lr=.025, foreach=False).step()
    expected = {"scores": r, "loss": error, "grad.input": x.grad}
    expected.update({"grad."+k: v.grad for k, v in ref.named_parameters()})
    expected.update(ref.state_dict())
    compare(load_file(tmp/"step.safetensors"), expected, f"Boros to PyTorch {torch.__version__}")

    fresh = TorchSpiral().double()
    st.save_model(model, tmp/"updated.safetensors")
    fresh.load_state_dict(load_file(tmp/"updated.safetensors"))
    torch.testing.assert_close(fresh(x), ref(x), rtol=2e-12, atol=2e-12)

    if candle:
        out = tmp/"candle.safetensors"
        subprocess.run([candle, initial, out], check=True, timeout=60)
        values = st.load_file(out)
        compare({key: torch.tensor(v.tolist(), dtype=torch.float64) for key, v in values.items()},
                expected, "Candle to Boros")
        clone = SpiralNet()
        clone.load_state_dict({k: values[k] for k in model.state_dict()})
        with b.no_grad():
            a = torch.tensor(clone(bx).tolist(), dtype=torch.float64)
            torch.testing.assert_close(a, ref(x), rtol=2e-12, atol=2e-12)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--candle", type=Path, help="path to the release-mode interop example")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(61703)
    with TemporaryDirectory(prefix="boros-interop-") as directory:
        readers(Path(directory))
        step(Path(directory), args.candle)
