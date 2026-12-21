#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train a causal Transformer to emit a six-digit string in reverse order."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

if __name__ == "__main__" and not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import boros as b
from boros import nn, optim, runtime
from boros.utils.data import DataLoader, TensorDataset

LENGTH = 6
SEP = 10
TRAIN = 2048
VALID = 256
TEST = 512
BATCH = 32
EPOCHS = 6
SEED = 891


class Reverse(nn.Module):
    """One vocabulary for digits and a separator. No cross-example attention."""

    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(11, 32)
        self.position = nn.Embedding(2*LENGTH, 32)
        block = nn.TransformerEncoderLayer(
            32, 4, 64, dropout=0.05, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, 2, norm=nn.LayerNorm(32))
        self.head = nn.Linear(32, 10)

    def forward(self, tokens):
        x = self.token(tokens) + self.position(b.arange(tokens.shape[1]))
        return self.head(self.encoder(x, is_causal=True))


def sequences():
    ids = random.Random(6431).sample(range(10**LENGTH), TRAIN+VALID+TEST)
    return [[int(d) for d in str(i).zfill(LENGTH)] for i in ids]


def dataset(rows):
    # At and after SEP, predict the next digit. The first six predictions
    # are ignored. Only earlier targets enter a position's visible prefix.
    xs = [row + [SEP] + row[::-1][:-1] for row in rows]
    ys = [[-100]*LENGTH + row[::-1] for row in rows]
    return TensorDataset(b.tensor(xs), b.tensor(ys))


def generate(model, rows):
    saved = model.training
    model.eval()
    predicted = []
    with b.no_grad():
        for start in range(0, len(rows), BATCH):
            prompts = [row + [SEP] for row in rows[start:start+BATCH]]
            for _ in range(LENGTH):
                # Every step sees the prompt and only the model's previous predictions.
                digits = model(b.tensor(prompts))[:, -1, :].argmax(-1).tolist()
                for prompt, digit in zip(prompts, digits, strict=True):
                    prompt.append(int(digit))
            predicted.extend(p[LENGTH+1:] for p in prompts)
    model.train(saved)
    return predicted


def score(model, rows, output=None):
    predicted = generate(model, rows)
    exact, digits = 0, 0
    for prompt, answer in zip(rows, predicted, strict=True):
        expected = prompt[::-1]
        exact += answer == expected
        digits += sum(a == y for a, y in zip(answer, expected, strict=True))

    def text(row):
        return "".join(map(str, row))

    if output is not None:
        output.write_text("".join(f"{text(x)} {text(y)}\n"
                                  for x, y in zip(rows, predicted, strict=True)), encoding="ascii")
    return {
        "sequences": len(rows), "sequences_correct": exact, "digits": len(rows)*LENGTH,
        "digits_correct": digits, "examples": [
            {"prompt": text(prompt), "generated": text(answer), "expected": text(prompt[::-1])}
            for prompt, answer in zip(rows[:8], predicted[:8], strict=True)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--validation", action="store_true", help="use the validation split only")
    args = parser.parse_args()
    out = args.output
    out.mkdir(mode=0o700)
    b.manual_seed(SEED)
    model = Reverse()
    opt = optim.AdamW(model.parameters(), lr=.004, betas=(.9, .98), weight_decay=.01)
    rows = sequences()
    loader = DataLoader(dataset(rows[:TRAIN]), BATCH, shuffle=True, seed=94)
    history = []
    for epoch in range(EPOCHS):
        loss_sum = 0.
        for x, y in loader:
            opt.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.transpose(1, 2), y, ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item()
        history.append(loss_sum/len(loader))
        print(f"Epoch {epoch+1:2d}    cross-entropy {history[-1]:.6f}", flush=True)
    saved = out / "reverse.safetensors"
    head = b.save_checkpoint(saved, model, opt, metadata={"epochs": str(EPOCHS)})
    fresh = Reverse()
    b.load_checkpoint(saved, fresh, optim.AdamW(fresh.parameters()), expect=head)
    prompts = rows[TRAIN:TRAIN+VALID] if args.validation else rows[TRAIN+VALID:]
    predictions = out / "generated.txt"
    stats = score(fresh, prompts, predictions)
    b.manual_seed(SEED)
    initial = score(Reverse(), prompts)
    stats.update(untrained_sequences_correct=initial["sequences_correct"],
                 untrained_digits_correct=initial["digits_correct"],
                 predictions_sha256=sha256(predictions.read_bytes()).hexdigest(),
                 graph_sha256=sha256(runtime.executable("graph").read_bytes()).hexdigest())
    print(f"Before training {initial['sequences_correct']}/{len(prompts)} complete answers correct")
    print(f"Generated {stats['sequences_correct']}/{len(prompts)} complete answers correctly")
    for example in stats["examples"]:
        print(f"{example['prompt']} → {example['generated']}    target {example['expected']}")
    stats.update(split="validation" if args.validation else "test", seed=SEED,
                 parameters=sum(p.numel() for p in model.parameters()), steps=EPOCHS*len(loader),
                 epochs=EPOCHS, train_sequences=TRAIN, batch_size=BATCH,
                 train_loss=history, checkpoint_sha256=head)
    (out / "evidence.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
