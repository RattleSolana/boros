#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pass a signed two-layer classifier between three training workers."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys

if __package__:
    from ..classify.demo import FILES
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from examples.classify.demo import FILES

from boros import Sequential, load
from boros.data import Phase
from boros_run.records import digest, require
from boros_run.signing import public_id
from boros_run._resources import read


STAGES = (0, 40, 80, 120)
XOR = ([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0])


def dataset(directory, *, test=False):
    if directory is None:
        return XOR
    # Parse the exact bytes whose digest we just checked against the UCI split.
    _, name, expected = FILES[int(test)]
    raw = read(directory / name, 1 << 20)
    require(digest(raw) == expected, f"expected the official Optdigits {name}")
    rows = [list(map(int, line.split(b","))) for line in raw.splitlines()]
    return [row[:-1] for row in rows], [row[-1] for row in rows]


def recipe(digits):
    if digits is None:
        return Sequential(2, 8, 2, seed=12345, classifier=True), Phase(40, 0.1, 4, 1709)
    model = Sequential(64, 64, 10, seed=12345, scale=16, classifier=True)
    return model, Phase(40, 0.0625, 64, 1709)


def receive(stage, completed, initial, phase, data):
    path, owner, head = stage
    model = load(path, owner=owner, expect=head)
    require((model.widths, model.classifier, model.seed, model.scale) ==
            (initial.widths, initial.classifier, initial.seed, initial.scale),
            "unexpected model configuration")
    # Identical consecutive phases merge. Checking only the last phase or total
    # epochs would accept an earlier change of rate, batch size or shuffle.
    expected = (replace(phase, epochs=completed),) if completed else ()
    require(model.schedule == expected, "unexpected cumulative schedule")
    if completed:
        model.verify(*data)
    else:
        model.verify()
    return model


def run(args):
    initial, phase = recipe(args.digits)
    if args.command == "init":
        print(initial.save(args.out, sign_with=args.sign_with))
        return

    data = dataset(args.digits)
    if args.command == "advance":
        require(args.completed in STAGES[:-1] and args.epochs == phase.epochs,
                "assignment must cover the next 40 epochs from 0, 40 or 80")
        require(public_id(args.owner) != public_id(args.sign_with / "public.hex"),
                "use a different signing key for each participant")
        model = receive((args.model, args.owner, args.expect), args.completed, initial, phase, data)
        trained = model.fit(*data, **asdict(phase))
        print(trained.save(args.out, sign_with=args.sign_with))
        return

    require(args.epochs == STAGES[-1] and len(args.stage) == len(STAGES),
            "expected four receipts for 120 epochs")
    require(len({public_id(owner) for _, owner, _ in args.stage}) == len(STAGES),
            "expected distinct signers")
    receipts = []
    for completed, stage in zip(STAGES, args.stage, strict=True):
        final = receive(stage, completed, initial, phase, data)
        receipts.append((completed, final.updates))
    full = initial.fit(*data, **asdict(replace(phase, epochs=args.epochs)))
    require(final.epochs == args.epochs and final.parameters == full.parameters,
            "uninterrupted training disagrees")
    result = final.evaluate(*dataset(args.digits, test=True))
    for completed, updates in receipts:
        print(f"Accepted {completed:3} epochs and {updates:4} updates")
    print(f"Matched all {len(final.parameters):,} parameter bytes from uninterrupted training")
    print(f"Parameter SHA-256  {digest(final.parameters)}")
    sample = "XOR" if args.digits is None else "Held out"
    print(f"{sample}  {result['correct']}/{result['rows']} ({result['accuracy']:.2%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="sign the deterministic initial model")
    advance = commands.add_parser("advance", help="replay the assigned input, fit and sign")
    audit = commands.add_parser("audit", help="check all receipts against the agreed schedule")
    for command in (init, advance, audit):
        command.add_argument("--digits", type=Path, help="Optdigits directory (default XOR)")
    for command in (init, advance):
        command.add_argument("--sign-with", type=Path, required=True, help="local key directory")
        command.add_argument("--out", type=Path, required=True, help="new checkpoint")
    advance.add_argument("model", type=Path)
    advance.add_argument("--owner", type=Path, required=True, help="trusted previous public.hex")
    advance.add_argument("--expect", required=True, help="independently pinned previous head")
    advance.add_argument("--completed", type=int, required=True, help="assigned starting epoch")
    advance.add_argument("--epochs", type=int, required=True, help="assigned additional epochs")
    audit.add_argument("--epochs", type=int, required=True, help="expected total epochs")
    audit.add_argument("--stage", nargs=3, action="append", required=True,
                       metavar=("MODEL", "PUBLIC_KEY", "HEAD"), help="one trusted receipt in order")
    try:
        run(parser.parse_args())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
