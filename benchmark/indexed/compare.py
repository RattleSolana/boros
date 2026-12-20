#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare verified indexed and expanded training with the same tape and PyTorch fits."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
from time import perf_counter_ns as clock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import packet
from packet import METHODS, baseline, require, sha
import run as previous  # benchmark/digits/run.py, selected by packet.py


def indexed(args, checkpoint):
    # Use the same file, process and save boundaries as the FIT1 comparison.
    start = clock()
    with tempfile.TemporaryFile(dir=args.output) as stream:
        packet.request(args.demo / "train.csv", stream)
        size = stream.tell()
        stream.seek(0)
        ready = clock()
        trained = subprocess.check_output([args.indexed], stdin=stream, timeout=120)
        done = clock()
        with checkpoint.open("xb") as model:
            model.write(baseline.ENVELOPE + trained)
        end = clock()
        stream.seek(0)
        raw = stream.read()
    require(size == packet.IDX_BYTES and hashlib.sha256(raw).hexdigest() == packet.IDX_SHA,
            "wrong indexed request")
    return {"prepare": ready - start, "executable": done - ready,
            "write": end - done, "total": end - start}, raw


def check_scores(predictor, demo, checkpoints, torch, np):
    """Compare every native score on the test set outside the timer."""
    rows = np.loadtxt(demo / "test.csv", dtype=np.int32, delimiter=",")
    features = np.ascontiguousarray(rows[:, :64] / 16)
    model = checkpoints / "indexed.bin"
    layers = model.read_bytes()[12:]
    scalar = baseline.classify.read_model(model, 120)
    results = bytearray()
    for offset in range(0, len(rows), 64):
        batch = features[offset:offset + 64]
        header = struct.pack("<4s4B", b"PRD1", 2, len(batch), 64, 0)
        request = header + batch.tobytes() + layers
        scores = subprocess.check_output([predictor], input=request, timeout=30)
        require(len(scores) == len(batch) * 80, "short prediction output")
        for i, values in enumerate(struct.iter_unpack("<10d", scores)):
            _, expected = baseline.classify.infer(rows[offset + i, :64].tolist(), scalar)
            require(struct.pack("<10d", *expected) == struct.pack("<10d", *values),
                    "Rattle output differs from the scalar forward pass")
        results.extend(scores)
    digest = hashlib.sha256(results).hexdigest()
    require(digest == packet.SCORES_SHA, "changed raw Rattle scores")
    truth = np.frombuffer(results, dtype="<f8").reshape(-1, 10)
    require(np.count_nonzero(truth.argmax(1) == rows[:, 64]) == 1732, "wrong accuracy")
    checks = {"rattle_sha256": digest}
    for name in ("manual", "autograd"):
        params = baseline.classify.read_model(checkpoints / f"{name}.bin", 120)
        x = torch.from_numpy(features)
        for i, (w, b) in enumerate(params):
            weight = torch.tensor(w, dtype=torch.float64).view(-1, len(b))
            x = torch.addmm(torch.tensor(b, dtype=torch.float64), x, weight)
            if i == 0:
                x = x.relu()
        scores = x.numpy()
        require(np.array_equal(scores.argmax(1), truth.argmax(1)), "different top prediction")
        maximum = float(np.max(np.abs(scores - truth)))
        require(maximum <= baseline.RECIPE["score_atol"], "PyTorch score disagreement")
        checks[name] = {"count": scores.size, "max_absolute_error": maximum,
                        "sha256": hashlib.sha256(scores.tobytes()).hexdigest()}
    return checks


def inputs(args):
    files = {name: sha(args.demo / name) for name in baseline.FILES}
    require(files == baseline.FILES, "use the original Optdigits splits and published model")
    files["classify"] = sha(args.demo / "classify")
    targets = {"train_net": args.trainer, "indexed_fit": args.indexed, "predict_net": args.predictor}
    for name, digest in packet.pins().items():
        files[name] = sha(targets[name])
        require(files[name] == digest, f"{name} differs from pinned verdict")
    return files


def worker(args):
    os.sched_setaffinity(0, {args.cpu})
    os.environ.update(baseline.THREADS)
    start = clock()
    import numpy as np
    import torch
    import threadpoolctl

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    setup = clock() - start
    require(torch.version.cuda is None and torch.version.hip is None, "use CPU-only PyTorch")
    pools = [{"api": p["internal_api"], "threads": p["num_threads"]}
             for p in threadpoolctl.threadpool_info()]
    require(pools and all(p["threads"] == 1 for p in pools), "unexpected thread count")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    runtime = {
        "cpu": cpu, "affinity": sorted(os.sched_getaffinity(0)), "linux": platform.release(),
        "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__,
        "torch": str(torch.__version__), "threadpoolctl": threadpoolctl.__version__,
        "torch_threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "threads": {key: os.environ[key] for key in baseline.THREADS},
        "pools": sorted(pools, key=lambda p: p["api"]),
    }
    require(runtime["torch_threads"] == [1, 1], "unexpected PyTorch threads")
    manifest = {"runtime": runtime, "files_sha256": inputs(args), "sources_sha256": packet.sources()}
    # Reuse the balanced five-way schedule, with indexed training in the replay position.
    order = ["indexed" if m == "replay" else m for m in previous.order(args.trial)]
    require(sorted(order) == sorted(METHODS), "unexpected schedule")
    train = args.demo / "train.csv"
    published = (args.demo / "digits.bin").read_bytes()
    times, hashes, requests = {}, {}, {}
    result = {"manifest": manifest}
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        folder = Path(scratch)
        for name in order:
            path = folder / f"{name}.bin"
            if name == "indexed":
                times[name], data = indexed(args, path)
                requests[name] = hashlib.sha256(data).hexdigest()
            elif name == "fit":
                times[name], requests[name] = previous.packet(args, path, "fit")
            elif name == "tape":
                times[name] = previous.tape(args.demo, path)
            else:
                times[name] = previous.pytorch(train, path, name, torch, np)
            if name in ("fit", "indexed", "tape"):
                require(path.read_bytes() == published, f"changed {name} model")
            retained = args.output / path.name
            if args.trial == -1:
                with retained.open("xb") as f:
                    f.write(path.read_bytes())
            require(path.read_bytes() == retained.read_bytes(), f"unstable {name} model")
            hashes[name] = sha(path)
        if args.trial == -1:
            result["expansion"] = packet.inspect(data)
            result["torch_fit1_sha256"] = previous.check_schedule(train, torch, np)
            result["evaluation"] = previous.check_predictions(args.demo, args.output, folder, torch, np)
            result["native_scores"] = check_scores(args.predictor, args.demo, args.output, torch, np)
            lib = Path(torch.__file__).resolve().parent / "lib"
            result["torch_library_sha256"] = {
                name: sha(lib / name) for name in ("libtorch.so", "libtorch_cpu.so", "libc10.so")
            }
    result["sample"] = {
        "order": order, "python_import_and_setup_ns": setup, "times_ns": times,
        "checkpoint_sha256": hashes, "request_sha256": requests,
    }
    return result


def collect(args):
    inputs(args)
    args.output.mkdir(mode=0o700)
    record = {"format": 1, "recipe": baseline.RECIPE, "request_bytes": packet.sizes(), "samples": []}
    for index in range(-1, args.rounds):
        command = [sys.executable, "-B", Path(__file__).resolve(), args.demo, args.indexed,
                   args.trainer, args.predictor, args.output, "--cpu", str(args.cpu),
                   "--trial", str(index)]
        if args.lock:
            command = ["flock", "--close", "-x", args.lock, *command]
        trial = json.loads(subprocess.check_output(command, text=True))
        sample = trial.pop("sample")
        if index == -1:
            record.update(trial)
            record["warmup"] = sample
        else:
            require(trial["manifest"] == record["manifest"], "host, sources or binaries changed")
            require(sample["checkpoint_sha256"] == record["warmup"]["checkpoint_sha256"],
                    "changed checkpoint")
            record["samples"].append(sample)
        tag = "Warm-up" if index < 0 else f"Round {index + 1}/{args.rounds}"
        durations = " ".join(f"{k} {v['total'] / 1e6:.1f}" for k, v in sample["times_ns"].items())
        print(f"{tag} in ms  {durations}", flush=True)
    record["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with (args.output / "results.json").open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("demo", type=Path, help="completed examples/classify demo directory")
    cli.add_argument("indexed", type=Path, help="pinned indexed_fit executable")
    cli.add_argument("trainer", type=Path, help="pinned train_net executable")
    cli.add_argument("predictor", type=Path, help="pinned predict_net executable")
    cli.add_argument("output", type=Path, help="new directory for measurements and checkpoints")
    cli.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    cli.add_argument("--rounds", type=int, default=20, help="positive multiple of 10")
    cli.add_argument("--lock", type=Path, help="optional flock path held for each trial")
    cli.add_argument("--trial", type=int, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.cpu not in os.sched_getaffinity(0) or platform.machine() != "x86_64":
        cli.error("choose an available x86-64 CPU on Linux")
    if args.rounds < 10 or args.rounds % 10:
        cli.error("--rounds must be a positive multiple of 10")
    for key in ("demo", "indexed", "trainer", "predictor", "output"):
        setattr(args, key, getattr(args, key).resolve())
    if args.trial is None:
        collect(args)
    else:
        print(json.dumps(worker(args), allow_nan=False))


if __name__ == "__main__":
    main()
