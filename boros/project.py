# SPDX-License-Identifier: Apache-2.0
"""Make, replay and use a local starter network. No network requests or data uploads."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess

from boros_run.records import digest, encode, read, require, unhex, unique_write
from boros_run._resources import ROOT
from . import Sequential, _bundle, portable, runtime
from . import _tabular as table

_LIMIT = 512 << 10
_FORMAT = "BOROS-PROJECT-1"


def _engine(option):
    if option == "portable":
        return option
    # Never retry a failed native check on the Python path.
    if (option == "auto" and not os.environ.get("BOROS_BIN_DIR") and
            not (ROOT/"runtime").exists() and not (ROOT/"bazel-bin").exists()):
        return "portable"
    for name in ("train_net", "verify_net", "predict_net", "classify_net",
                 "indexed_fit", "indexed_verify_net", "permutation"):
        runtime.executable(name)
    return "rattle"


def _replay(model, data, engine):
    if engine == "rattle":
        model.verify(data.x, data.y)
    else:
        portable.replay(model, data.x, data.y)


def _predict(model, x, transform, engine):
    raw = model.predict(x) if engine == "rattle" else portable.predict(model, x)
    return table.decode(raw, transform)


def _metrics(data, predictions):
    n = len(data.truth)
    if data.labels:
        counts = Counter(data.y)
        majority = data.labels[max(range(len(data.labels)), key=counts.__getitem__)]
        baseline = data.truth.count(majority)
        correct = sum(a == b for a, b in zip(data.truth, predictions, strict=True))
        actual = Counter(data.truth)
        hits = Counter(a for a, b in zip(data.truth, predictions, strict=True) if a == b)
        return {"metric": "accuracy", "score": correct/n, "correct": correct,
                "balanced_accuracy": math.fsum(hits[k]/v for k, v in actual.items()) / len(actual),
                "baseline": "most frequent training class", "baseline_score": baseline/n,
                "beats_baseline": correct > baseline}
    center = data.transform["output"][0]
    baseline = math.sqrt(math.fsum((y-center)**2 for y in data.truth)/n)
    error = math.sqrt(math.fsum((a-b)**2 for a, b in zip(data.truth, predictions, strict=True))/n)
    return {"metric": "root mean squared error", "score": error, "baseline": "training mean",
            "baseline_score": baseline, "beats_baseline": error < baseline}


def _report(model, data, predictions, hashes, recipe, engine):
    report = {
        "format": _FORMAT, "files": hashes, "data_sha256": data.data_sha256,
        "split": data.method, "train_rows": len(data.x), "test_rows": len(data.truth),
        "widths": list(model.widths), "epochs": model.epochs, "updates": model.updates,
        "warnings": data.warnings, **_metrics(data, predictions),
    }
    if recipe["source"] == "circle":
        points = [[0.0, 0.0], [0.95, 0.95]]
        inputs = [table.scale(p, data.transform["inputs"]) for p in points]
        guesses = _predict(model, inputs, data.transform, engine)
        report["examples"] = [{"point": p, "prediction": v} for p, v in zip(points, guesses, strict=True)]
    return report


def _result(report, engine):
    return {**report, "report_sha256": digest(encode(report)), "engine": engine,
            "replay": "Rattle matched" if engine == "rattle" else "Python matched, Rattle replay pending"}


def build(out, recipe, csv, option, train, script):
    require(not out.exists(), "choose a new output directory")
    data = table.prepare(recipe, csv)
    engine = _engine(option)
    fit = Sequential.fit if engine == "rattle" else portable.fit
    model = train(data, fit)
    require(type(model) is Sequential and model.classifier == bool(data.labels)
            and model.widths[-1] == (len(data.labels) or 1), "model does not match the selected target")
    _replay(model, data, engine)
    predictions = _predict(model, data.held_out, data.transform, engine)
    files = {"recipe.json": encode(recipe), "transform.json": encode(data.transform),
             "train.py": script, "model.bnet": model._checkpoint(None), "boros.pyz": _bundle.build()}
    hashes = {key: digest(value) for key, value in files.items()}
    report = _report(model, data, predictions, hashes, recipe, engine)
    result = _result(report, engine)
    out.mkdir(mode=0o700)
    unique_write(out/".gitignore", b"*\n")
    for key, value in files.items():
        unique_write(out/key, value)
    unique_write(out/"report.json", encode(report))
    return result


def _load(folder, expect):
    unhex(expect, 32)
    raw = read(folder/"report.json", _LIMIT)
    require(digest(raw) == expect, "project differs from the supplied report digest")
    report = json.loads(raw)
    require(isinstance(report, dict) and report.get("format") == _FORMAT, "unknown project format")
    hashes = report.get("files")
    expected = {"recipe.json", "transform.json", "train.py", "model.bnet", "boros.pyz"}
    require(type(hashes) is dict and set(hashes) == expected, "unexpected project files")
    contents = {}
    for name in ("recipe.json", "transform.json", "train.py", "boros.pyz"):
        data = read(folder/name, _LIMIT)
        require(digest(data) == hashes[name], f"{name} differs from the recorded bytes")
        contents[name] = data
    unhex(hashes["model.bnet"], 32)
    model = Sequential.load(folder/"model.bnet", expect=hashes["model.bnet"])
    return model, json.loads(contents["recipe.json"]), json.loads(contents["transform.json"]), report


def verify(folder, expect, csv, option):
    model, recipe, transform, report = _load(folder, expect)
    data = table.prepare(recipe, csv)
    require(data.data_sha256 == report.get("data_sha256"), "data differs from the original source")
    require(encode(data.transform) == encode(transform), "training preprocessing differs")
    require(bool(data.labels) == model.classifier and model.widths[-1] == (len(data.labels) or 1),
            "checkpoint task differs")
    engine = _engine(option)
    _replay(model, data, engine)
    predicted = _predict(model, data.held_out, transform, engine)
    recomputed = _report(model, data, predicted, report["files"], recipe, engine)
    require(digest(encode(recomputed)) == expect, "recomputed result differs from the pinned report")
    return _result(recomputed, engine)


def predict(folder, expect, csv, out, option):
    model, recipe, transform, _ = _load(folder, expect)
    x = table.new_rows(csv, recipe, transform)
    engine = _engine(option)
    values = _predict(model, x, transform, engine)
    payload = encode({"predictions": values})
    unique_write(out, payload)
    return {"rows": len(values), "predictions_sha256": digest(payload), "engine": engine}


def _mode(parser):
    parser.add_argument("--engine", choices=("auto", "rattle", "portable"), default="auto",
                        help="prefer installed Rattle programs, or require an explicit engine")


def _destination(parser):
    parser.add_argument("--out", type=Path, required=True, help="new local output directory")
    _mode(parser)


def arguments(parser):
    commands = parser.add_subparsers(dest="action", required=True)
    demo = commands.add_parser("demo", help="teach a network to recognize points inside a circle")
    _destination(demo)
    profile = commands.add_parser("inspect", help="count columns and missing or numeric values")
    profile.add_argument("csv", type=Path)
    profile.add_argument("--names", action="store_true", help="include column headers")
    fit = commands.add_parser("train", help="fit a neural network to a CSV with a header")
    fit.add_argument("csv", type=Path)
    fit.add_argument("--task", required=True, choices=("classification", "regression"))
    fit.add_argument("--target", required=True, help="name of the answer column")
    fit.add_argument("--features", required=True, nargs="+", help="numeric columns available at prediction")
    split = fit.add_mutually_exclusive_group()
    split.add_argument("--group", help="keep rows with the same group identifier together")
    split.add_argument("--time", help="hold out the latest numeric times or ISO timestamps")
    _destination(fit)
    for name, help_text in (("verify", "replay training and recompute the holdout score"),
                            ("predict", "use a project with a new features-only CSV")):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("project", type=Path)
        cmd.add_argument("--expect", required=True, help="independently saved report SHA-256")
        _mode(cmd)
        if name == "verify":
            cmd.add_argument("--csv", type=Path, help="original CSV, omit for the synthetic example")
        else:
            cmd.add_argument("csv", type=Path)
            cmd.add_argument("--out", type=Path, required=True, help="new private JSON prediction file")


def main(args):
    if args.action == "inspect":
        result = table.inspect(args.csv, args.names)
    elif args.action == "verify":
        result = verify(args.project, args.expect, args.csv, args.engine)
    elif args.action == "predict":
        result = predict(args.project, args.expect, args.csv, args.out, args.engine)
    else:
        from ._starter import train
        recipe = table.demo() if args.action == "demo" else {
            "source": "csv", "task": args.task, "features": args.features, "target": args.target,
            "group": args.group, "time": args.time,
        }
        result = build(args.out, recipe, getattr(args, "csv", None), args.engine, train,
                       _bundle.source("boros/_starter.py"))
    print(json.dumps(result, indent=2, allow_nan=False))


def rerun(script, train):
    """Entry point for train.py. The verification command never executes project files."""
    parser = argparse.ArgumentParser(description="Retrain with your edited model and the saved recipe")
    _destination(parser)
    parser.add_argument("--csv", type=Path, help="original CSV, omit for the synthetic example")
    args = parser.parse_args()
    try:
        path = Path(script).resolve()
        recipe = json.loads(read(path.with_name("recipe.json"), _LIMIT))
        print(json.dumps(build(args.out, recipe, args.csv, args.engine, train, read(path, _LIMIT)), indent=2))
    except (OSError, ValueError, OverflowError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


def entrypoint():
    parser = argparse.ArgumentParser(prog="boros.pyz", description=__doc__)
    arguments(parser)
    try:
        main(parser.parse_args())
    except (OSError, ValueError, OverflowError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
