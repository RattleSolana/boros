# SPDX-License-Identifier: Apache-2.0
"""Train, check and use Rattle dense networks on x86-64 Linux."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from . import Sequential, load, classification, optim
from .data import csv_rows, csv_training
from .runtime import PROGRAMS, executable


def arguments():
    parser = argparse.ArgumentParser(prog="boros", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    from . import project
    project.arguments(commands.add_parser("project", help="build a first neural network or use your own CSV"))
    commands.add_parser("doctor", help="check availability and pinned executable identities")
    mnist = commands.add_parser("mnist", help="train and replay the wide MNIST classifier")
    mnist.add_argument("--out", type=Path, required=True, help="new directory to receive the run")
    mnist.add_argument("--data", type=Path, required=True, help="directory of four IDX gzip files")
    mnist.add_argument("--download", action="store_true", help="fetch missing pinned files")
    digits = commands.add_parser("digits", help="train, replay and inspect UCI Optdigits",
                                 description="Download and verify UCI Optdigits or use a local ZIP. "
                                             "Train, resume, replay a one-bit edit and export a viewer.")
    digits.add_argument("--out", type=Path, required=True, help="new directory to receive the run")
    digits.add_argument("--archive", type=Path, help="use a local UCI archive instead of downloading")
    digits.add_argument("--handoff", action="store_true",
                        help="also try three local signed workers (requires cryptography)")
    for name, description in [
        ("train", "fit a new dense network from a numeric CSV"),
        ("resume", "replay a checkpoint, then train for more epochs"),
        ("submit", "sign a continuation linked to an exact parent checkpoint"),
        ("verify-submission", "check a worker's signed continuation against an expected update"),
        ("verify", "replay the original training CSV from initialization"),
        ("diagnose", "locate changed bits relative to replay of the training CSV"),
        ("predict", "print labels or regression predictions for a features-only CSV"),
        ("assess", "classify and count matches in Rattle for a labeled classifier CSV"),
        ("evaluate", "calculate held-out error and optional classification accuracy"),
        ("inspect", "show model dimensions, schedule, and parameter digest"),
    ]:
        cmd = commands.add_parser(name, help=description, description=description)
        link = name in ("submit", "verify-submission")
        if name != "train":
            cmd.add_argument("model", type=Path, help="Boros network checkpoint")
            cmd.add_argument("--owner", type=Path, help="trusted public.hex for a signed model")
            cmd.add_argument("--expect", required=link,
                             help="independently pinned checkpoint SHA-256")
        if link:
            cmd.add_argument("--context", help="agreed SHA-256 of the task or round description")
        if name == "verify-submission":
            cmd.add_argument("--submission", type=Path, required=True, help="submission directory")
            cmd.add_argument("--worker", type=Path, required=True, help="trusted worker public.hex")
        if name == "verify":
            cmd.add_argument("data", type=Path, nargs="?", help="original CSV for trained models")
        elif name != "inspect":
            cmd.add_argument("data", type=Path, help="headerless, unquoted CSV")
        if name == "train":
            mode = cmd.add_mutually_exclusive_group(required=True)
            mode.add_argument("--outputs", type=int, choices=range(1, 4097), metavar="N",
                              help="last N columns are regression targets")
            mode.add_argument("--classes", type=int, choices=range(2, 4097), metavar="N",
                              help="last column contains integers from 0 through N-1")
            cmd.add_argument("--hidden", type=int, nargs="+", metavar="WIDTH",
                             help="hidden widths, e.g. --hidden 16 8")
            cmd.add_argument("--loss", choices=["squared_error", "mse", "cross_entropy"],
                             default="squared_error")
            cmd.add_argument("--optimizer", choices=["sgd", "adam", "adamw"])
            cmd.add_argument("--momentum", type=float, help="coefficient for SGD")
            cmd.add_argument("--weight-decay", type=float, help="AdamW decay, default 0.01")
            cmd.add_argument("--seed", type=int, default=12345,
                             help="initialization seed, use 0 for zero-initialized single layer")
            cmd.add_argument("--scale", type=float, default=1.0,
                             help="divide each input by this value, saved with the model")
        if name in ("train", "resume", "submit"):
            cmd.add_argument("--out", type=Path, required=True,
                             help="new submission directory" if link else "new checkpoint filename")
            cmd.add_argument("--sign-with", type=Path, required=link, help="local signing key directory")
        if name in ("train", "resume") or link:
            cmd.add_argument("--epochs", type=int, default=1, help="additional full passes")
            cmd.add_argument("--lr", type=float, help="learning rate before division by batch size")
            cmd.add_argument("--batch-size", type=int, help="mini-batch size, up to 4096 in v2")
            order = cmd.add_mutually_exclusive_group()
            order.add_argument("--shuffle-seed", type=int, help="epoch-specific shuffling seed")
            order.add_argument("--no-shuffle", action="store_true", help="keep CSV row order")
        if name == "verify":
            cmd.add_argument("--expanded", action="store_true",
                             help="expand each selected row separately for replay")
        if name == "diagnose":
            cmd.add_argument("--limit", type=int, default=16, help="report at most N changed bytes")
        if name == "predict":
            options = cmd.add_mutually_exclusive_group()
            options.add_argument("--scores", action="store_true", help="print raw output rows")
            options.add_argument("--probabilities", action="store_true", help="print softmax rows")
            options.add_argument("--log-probabilities", action="store_true", help="print log softmax")
    return parser


def describe(model):
    from boros_run.records import digest
    return {
        "format": "BOROSNET2" if model._wide else "BOROSNET1",
        "loss": model.loss, "optimizer": {"name": type(model.optimizer).__name__,
                                          **asdict(model.optimizer)},
        "state_sha256": digest(model.state_bytes),
        "widths": list(model.widths), "classifier": model.classifier,
        "epochs": model.epochs, "updates": model.updates, "seed": model.seed,
        "scale": model.scale, "parameter_sha256": digest(model.parameters),
        "schedule": [asdict(phase) for phase in model.schedule],
        "replay_required": model.replay_required, "signing_required": model.signing_required,
    }


def _optimizer(args):
    if args.momentum is not None and args.optimizer not in (None, "sgd"):
        raise ValueError("--momentum applies to SGD")
    if args.weight_decay is not None and args.optimizer != "adamw":
        raise ValueError("--weight-decay requires --optimizer adamw")
    if args.optimizer == "adamw":
        return optim.AdamW(weight_decay=0.01 if args.weight_decay is None else args.weight_decay)
    if args.optimizer == "adam":
        return optim.Adam()
    if args.optimizer or args.momentum is not None or (args.batch_size or 0) > 64:
        return optim.SGD(momentum=0 if args.momentum is None else args.momentum)
    return None


def main(args):
    if args.command == "project":
        from . import project
        return project.main(args)
    from boros_run._resources import INSTALLED
    if args.command == "mnist":
        if INSTALLED:
            from boros_run._data.examples.mnist.checked import reproduce
        else:
            from examples.mnist.checked import reproduce
        reproduce(args.out, args.data, args.download)
        return
    if args.command == "digits":
        if INSTALLED:
            from boros_run._data.examples.classify.checked import reproduce
        else:
            from examples.classify.checked import reproduce
        for name in PROGRAMS:
            executable(name)
        reproduce(args.out, args.archive, args.handoff)
        return
    if args.command == "doctor":
        for name in PROGRAMS:
            executable(name)
            print(f"{name} matches the pinned verdict")
        return
    if args.command in ("train", "resume", "submit", "verify-submission"):
        options = {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size}
        if args.no_shuffle or args.shuffle_seed is not None:
            options["shuffle_seed"] = None if args.no_shuffle else args.shuffle_seed
    if args.command in ("submit", "verify-submission"):
        from . import submission
        options.update(expect=args.expect, owner=args.owner, context=args.context)
        if args.command == "submit":
            head = submission.submit(args.model, args.data, out=args.out,
                                     sign_with=args.sign_with, **options)
        else:
            head = submission.verify(args.model, args.data, submission=args.submission,
                                     worker=args.worker, **options)
        print(head)
        return
    if args.command == "train":
        classifier = args.classes is not None
        n = args.classes if classifier else args.outputs
        x, y = csv_training(args.data, n, classifier)
        model = Sequential(len(x[0]), *(args.hidden or ()), n, seed=args.seed,
                           scale=args.scale, classifier=classifier, loss=args.loss,
                           optimizer=_optimizer(args))
    else:
        model = load(args.model, owner=args.owner, expect=args.expect)
        if args.command == "inspect":
            print(json.dumps(describe(model), indent=2))
            return
        if args.command == "predict":
            data = csv_rows(args.data)
            if args.probabilities:
                predicted = model.predict_proba(data)
            elif args.log_probabilities:
                predicted = model.log_softmax(data)
            elif model.classifier and not args.scores:
                predicted = classification.classify(model, data)
            else:
                predicted = model.scores(data)
            for row in predicted:
                print(",".join(map(str, row)) if isinstance(row, list) else row)
            return
        if args.command == "verify" and args.data is None:
            model.verify()
            print("accepted deterministic initialization, 0 updates")
            return
        x, y = csv_training(args.data, model.widths[-1], model.classifier)

    if args.command == "verify":
        model.verify(x, y, expanded=args.expanded)
        print(f"accepted {model.epochs} epochs, {model.updates} updates, "
              f"{len(model.parameters)} parameter bytes")
    elif args.command == "diagnose":
        report = model.diagnose(x, y, limit=args.limit)
        print(json.dumps(report, indent=2))
        if not report["match"]:
            raise SystemExit(1)
    elif args.command == "assess":
        print(json.dumps(classification.assess(model, x, y), allow_nan=False))
    elif args.command == "evaluate":
        print(json.dumps(model.evaluate(x, y), allow_nan=False))
    else:
        if args.command == "resume" and args.owner and not args.sign_with:
            raise ValueError("choose --sign-with to sign the continuation of a signed checkpoint")
        fitted = model.fit(x, y, **options)
        head = fitted.save(args.out, sign_with=args.sign_with)
        print(f"trained {fitted.epochs} epochs, {fitted.updates} updates, "
              f"{len(fitted.parameters)} parameter bytes", file=sys.stderr)
        # Keep stdout machine-readable so the caller can pin a head directly.
        print(head)


def entrypoint():
    cli = arguments()
    try:
        main(cli.parse_args())
    except (OSError, ValueError, OverflowError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    entrypoint()
