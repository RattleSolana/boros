# SPDX-License-Identifier: Apache-2.0
"""Exchange signed Linear assignments, replay replies and resume a checked run."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ._resources import ROOT, Batch, zeros
from .execution import Verifier, Worker, train
from .records import digest, encode, load_record, require, unique_write

try:
    from .protocol import Assignment, History
    from .signing import generate, key_id, private_key, public_id
except ModuleNotFoundError as missing:
    if missing.name != "cryptography":
        raise
    raise SystemExit("boros-run requires the signing extra. Install cryptography>=46.0.0.") from None

RUNTIME = Path(os.environ.get("BOROS_BIN_DIR") or ROOT / "runtime")
DEFAULT_VERIFIER = (RUNTIME / "verify" if RUNTIME.is_dir() else ROOT / "bazel-bin/verify/verify")


DEFAULT_TRAINER = (RUNTIME / "linear_fit" if RUNTIME.is_dir()
                   else ROOT / "bazel-bin/examples/linear_fit/linear_fit")


def local_worker(args):
    # The explicit CSV option is retained for existing invocations only.
    return args.worker if args.worker is not None else Worker(args.linear_fit)


def demo(out, worker, verifier):
    """Leave only public demonstration records, no signing keys."""
    out.mkdir(mode=0o700)
    data = out / "train.csv"
    unique_write(data, b"1,3,-2,5\n-1,-1,0,-1\n")
    batch = Batch.from_csv(data, 3)
    with TemporaryDirectory(prefix="boros-demo-") as tmp:
        dirs = [Path(tmp) / name for name in ("owner", "left", "right")]
        owner, *workers = [generate(directory) for directory in dirs]
        for directory in dirs:
            unique_write(out / (directory.name + ".hex"), (directory / "public.hex").read_bytes())
        history = History(owner, batch)
        for name, steps in (("first", 4), ("resumed", 1)):
            job = history.assign(private_key(dirs[0]), workers, 0.125, steps)
            plan = out / (name + ".bplan")
            unique_write(plan, encode(job.record))

            def run(directory):
                assignment = Assignment.open(load_record(plan), owner, data)
                result = assignment.work(private_key(directory), worker)
                path = out / (name + "-" + directory.name + ".breply")
                unique_write(path, encode(result))
                return load_record(path)

            with ThreadPoolExecutor(max_workers=2) as pool:
                replies = list(pool.map(run, dirs[1:]))
            history.combine(job, replies[::-1], verifier)
            file = out / (name + ".brun")
            history.save(file)
            print(f"{file.name}  steps={history.completed}  head={history.head}")
            history = History.replay(file, history.head, owner, data, verifier)
    reference, _ = train(worker, batch, zeros(1, 3), 5, 0.125)
    require(reference == history.output, "uninterrupted training disagrees")
    unique_write(out / "parameters.bin", history.output)
    print(f"Both signed rounds replayed. Five uninterrupted steps match {digest(reference)}")
    print("Keep the resumed head and owner public key separately for verification.")


def run(args):
    if args.command == "keygen":
        print(generate(args.directory))
        return
    if args.command == "demo":
        demo(args.out, local_worker(args), Verifier(args.verifier))
        return
    if args.command == "verify":
        checked = History.replay(args.checkpoint, args.expect, public_id(args.owner),
                                 args.data, Verifier(args.verifier))
        if args.export:
            unique_write(args.export, checked.output)
        print(f"accepted rounds={len(checked.rounds)} steps={checked.completed} "
              f"model={digest(checked.output)} head={checked.head}")
        return

    if args.command == "assign":
        coordinator = private_key(args.key)
        owner = key_id(coordinator)
        batch = Batch.from_csv(args.data, args.outputs)
    else:
        owner = public_id(args.owner)
        plan = Assignment.open(load_record(args.plan), owner, args.data)
        batch = plan.batch

    require((args.previous is None) == (args.expect is None),
            "supply both --previous and its trusted --expect head")
    history = History(owner, batch)
    if args.previous:
        history = History.replay(args.previous, args.expect, owner, batch, Verifier(args.verifier))
    if args.command == "assign":
        workers = [public_id(path) for path in args.workers]
        job = history.assign(coordinator, workers, args.rate, args.steps)
        unique_write(args.out, encode(job.record))
        print(job.identifier)
        return

    history.check_parent(plan)
    if args.command == "work":
        result = plan.work(private_key(args.key), local_worker(args))
        unique_write(args.out, encode(result))
        print(digest(encode(result)))
    elif args.command == "check":
        slot, result = plan.check_result(load_record(args.reply), Verifier(args.verifier))
        print(f"accepted slot={slot} model={digest(result)}")
    else:
        require(len(args.replies) == len(plan.spec["workers"]), "one result per worker required")
        history.combine(plan, [load_record(path) for path in args.replies], Verifier(args.verifier))
        history.save(args.out)
        print(history.head)


def arguments():
    parser = argparse.ArgumentParser(prog="python3 -m boros_run", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("keygen", help="create a new local signing directory")
    gen.add_argument("directory", type=Path)
    commands = {
        "assign": "authorize one training round and its worker keys",
        "work": "train your assigned columns and sign the result",
        "check": "verify a single worker's signature and replay their result",
        "combine": "replay each result and the assembled model, then print the new head",
        "verify": "check a pinned history from zero and optionally export a layer",
        "demo": "run two local workers for two rounds with disposable signing keys",
    }
    for action, description in commands.items():
        cmd = sub.add_parser(action, help=description, description=description)
        cmd.add_argument("--verifier", type=Path, default=DEFAULT_VERIFIER,
                         help="trusted pinned //verify binary, defaults to the local build or runtime")
        if action != "demo":
            cmd.add_argument("--data", required=True, type=Path, help="original numeric CSV")
            cmd.add_argument("--expect", required=action == "verify", help="trusted previous head")
            if action != "verify":
                cmd.add_argument("--previous", type=Path, help="previous .brun for a continuation")
            if action != "assign":
                cmd.add_argument("--owner", type=Path, required=True, help="trusted owner public.hex")
        if action in ("assign", "work", "combine", "demo"):
            cmd.add_argument("--out", type=Path, required=True, help="new path, never overwritten")
        if action in ("assign", "work"):
            cmd.add_argument("--key", type=Path, required=True, help="your signing directory")
        if action in ("work", "check", "combine"):
            cmd.add_argument("--plan", type=Path, required=True)
        if action in ("work", "demo"):
            programs = cmd.add_mutually_exclusive_group()
            programs.add_argument("--linear-fit", type=Path, default=DEFAULT_TRAINER,
                                  help="trusted pinned LIN1 worker (default)")
            programs.add_argument("--csv-worker", "--worker", type=Path, dest="worker",
                                  help="explicitly use an experimental CSV worker")
        if action == "assign":
            cmd.add_argument("--outputs", type=int, required=True)
            cmd.add_argument("--rate", type=float, required=True)
            cmd.add_argument("--steps", type=int, required=True)
            cmd.add_argument("--workers", type=Path, nargs="+", required=True, help="public keys")
        elif action == "check":
            cmd.add_argument("--reply", type=Path, required=True)
        elif action == "combine":
            cmd.add_argument("--replies", type=Path, nargs="+", required=True)
        elif action == "verify":
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--export", type=Path, help="new BOROSLN1 file for inference")
    return parser


def entrypoint():
    cli = arguments()
    try:
        run(cli.parse_args())
    except (OSError, ValueError, OverflowError, subprocess.SubprocessError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    entrypoint()
