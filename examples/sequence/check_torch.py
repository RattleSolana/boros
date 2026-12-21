#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Load the Boros checkpoint directly with SafeTensors and generate with CPU PyTorch."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

from safetensors.torch import load_file
import torch
from torch import nn


class Reverse(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(11, 32)
        self.position = nn.Embedding(12, 32)
        layer = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=.05, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 2, nn.LayerNorm(32), enable_nested_tensor=False)
        self.head = nn.Linear(32, 10)

    def forward(self, tokens):
        length = tokens.shape[1]
        mask = torch.ones((length, length), dtype=torch.bool).triu(1)
        x = self.token(tokens) + self.position(torch.arange(length))
        return self.head(self.encoder(x, mask=mask))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="test run produced by reverse.py")
    folder = parser.parse_args().directory
    evidence = json.loads((folder / "evidence.json").read_bytes())
    snapshot = folder / "reverse.safetensors"
    expected = (folder / "generated.txt").read_bytes()
    if (evidence["split"] != "test" or
            sha256(snapshot.read_bytes()).hexdigest() != evidence["checkpoint_sha256"] or
            sha256(expected).hexdigest() != evidence["predictions_sha256"]):
        raise ValueError("expected test set outputs and matching checkpoint bytes")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    model = Reverse().eval()
    data = load_file(snapshot)
    model.load_state_dict({k[6:]: v for k, v in data.items() if k.startswith("model.")}, strict=True)

    ids = random.Random(6431).sample(range(1_000_000), 2048+256+512)
    train, validation, test = set(ids[:2048]), set(ids[2048:-512]), ids[-512:]
    assert len(set(test)) == 512 and not (set(test) & (train | validation))
    rows = [str(i).zfill(6) for i in test]
    prompt = torch.tensor([[int(c) for c in row]+[10] for row in rows])
    with torch.no_grad():
        for _ in range(6):
            digit = model(prompt)[:, -1].argmax(-1, keepdim=True)
            prompt = torch.cat([prompt, digit], dim=1)
    answers = ["".join(map(str, r)) for r in prompt[:, 7:].tolist()]
    actual = "".join(f"{p} {a}\n" for p, a in zip(rows, answers, strict=True))
    if actual.encode("ascii") != expected:
        raise ValueError("PyTorch and Boros generation differs")
    correct = sum(p[::-1] == a for p, a in zip(rows, answers, strict=True))
    if correct != evidence["sequences_correct"]:
        raise ValueError("score differs from the recorded test result")
    print(f"PyTorch {torch.__version__} matched all 3,072 generated digits, {correct}/512 exact")


if __name__ == "__main__":
    main()
