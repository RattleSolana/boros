#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure complete 120-epoch Optdigits fits and separate checkpoint replay."""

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

import comparison as test
from comparison import ENVELOPE, METHODS, REQUESTS, THREADS, TRAINERS, require, sha

sys.path.insert(0, str(test.SEQ))
import digits as recipe


def order(index):
    if index == -1:
        return list(METHODS)
    names = [METHODS[(index + i) % 5] for i in (0, 1, 4, 2, 3)]
    return names[::-1] if index % 2 else names


def torch_inputs(train, torch, np):
    data = np.loadtxt(train, delimiter=",", dtype=np.int32)
    x = torch.from_numpy(data[:, :64] / 16)
    y = torch.from_numpy(np.eye(10)[data[:, 64]])
    params = []
    for w, b in test.classify.initial():
        params += [torch.tensor(w, dtype=torch.float64).view(-1, len(b)),
                   torch.tensor(b, dtype=torch.float64)]
    return params, x, y


def batches(x, y, epoch, torch):
    # Keep a single shuffled epoch in memory, including its 47-row last batch.
    rows = torch.tensor(recipe.permutation(epoch))
    xs = x.index_select(0, rows).split(64)
    ys = y.index_select(0, rows).split(64)
    return [(a, b, 0.0625 / len(a)) for a, b in zip(xs, ys, strict=True)]


def layers(params):
    data = bytearray()
    for w, b in (params[:2], params[2:]):
        data.extend(struct.pack("<8sBB", b"BOROSLN1", *w.shape))
        data.extend(w.detach().numpy().tobytes())
        data.extend(b.detach().numpy().tobytes())
    return data


def check_schedule(train, torch, np):
    # Encode exactly what PyTorch sees. This runs outside the timer.
    params, x, y = torch_inputs(train, torch, np)
    digest = hashlib.sha256(struct.pack("<4sBBH", b"FIT1", 2, 0, 7200))
    digest.update(layers(params))
    for epoch in range(120):
        for a, b, rate in batches(x, y, epoch, torch):
            digest.update(struct.pack("<BBBBd", len(a), 64, 10, 0, rate))
            digest.update(a.numpy())
            digest.update(b.numpy())
    require(digest.hexdigest() == REQUESTS["fit"][1], "PyTorch inputs differ from FIT1")
    return digest.hexdigest()


def explicit(params, group, torch):
    w1, b1, w2, b2 = params
    relu_backward = torch.ops.aten.threshold_backward.default
    with torch.inference_mode():
        for x, y, rate in group:
            h = torch.addmm(b1, x, w1).relu_()
            dy = torch.addmm(b2, h, w2).sub_(y).mul_(2.0)
            # Use the old second-layer weight for this pullback.
            dz = relu_backward(dy @ w2.T, h, 0.0)
            w2.addmm_(h.T, dy, alpha=-rate)
            b2.add_(dy.sum(0), alpha=-rate)
            w1.addmm_(x.T, dz, alpha=-rate)
            b1.add_(dz.sum(0), alpha=-rate)


def reverse_mode(params, group, torch):
    w1, b1, w2, b2 = params
    for x, y, rate in group:
        h = torch.addmm(b1, x, w1).relu()
        residual = torch.addmm(b2, h, w2) - y
        gradients = torch.autograd.grad(residual.square().sum(), params)
        with torch.no_grad():
            for p, grad in zip(params, gradients, strict=True):
                p.add_(grad, alpha=-rate)


def pytorch(train, path, mode, torch, np):
    update = explicit if mode == "manual" else reverse_mode
    start = clock()
    params, x, y = torch_inputs(train, torch, np)
    if mode == "autograd":
        for p in params:
            p.requires_grad_()
    updates = 0
    for epoch in range(120):
        group = batches(x, y, epoch, torch)
        ready = clock()
        update(params, group, torch)
        updates += clock() - ready
    done = clock()
    with path.open("xb") as output:
        output.write(ENVELOPE + layers(params))
    end = clock()
    return {"prepare": done - start - updates, "updates": updates, "write": end - done,
            "total": end - start}


def packet(args, path, mode):
    claim = args.demo / "digits.bin" if mode == "replay" else None
    binary = args.verifier if claim else args.trainer
    start = clock()
    with tempfile.TemporaryFile(dir=args.output) as request:
        recipe.request(args.demo / "train.csv", claim, request)
        size = request.tell()
        request.seek(0)
        ready = clock()
        result = subprocess.check_output([binary], stdin=request, timeout=120)
        done = clock()
        times = {"prepare": ready - start, "executable": done - ready}
        if claim:
            require(not result, "unexpected replay output")
            times["total"] = done - start
        else:
            with path.open("xb") as output:
                output.write(ENVELOPE + result)
            end = clock()
            times["write"] = end - done
            times["total"] = end - start
        request.seek(0)
        actual = hashlib.file_digest(request, "sha256").hexdigest()
        require((size, actual) == REQUESTS[mode], f"changed {mode} request")
        return times, actual


def tape(demo, path):
    start = clock()
    report = subprocess.check_output(
        [demo / "classify", "train", demo / "train.csv", "120", path], timeout=120, text=True
    )
    end = clock()
    require(report.split() == ["epochs", "120", "examples", "3823", "updates", "7200"],
            "unexpected tape training report")
    return {"total": end - start}


def check_predictions(demo, out, folder, torch, np):
    metrics = test.analyze(demo, out)
    rows = np.loadtxt(demo / "test.csv", delimiter=",", dtype=np.int32)
    pixels = folder / "pixels.csv"
    np.savetxt(pixels, rows[:, :64], delimiter=",", fmt="%d")
    labels = test.classify.run(demo / "classify", "predict", out / "fit.bin", pixels)
    labels = bytes(map(int, labels.splitlines()))
    require(hashlib.sha256(labels).hexdigest() == metrics["labels_sha256"],
            "native Boros test predictions differ from scalar evaluation")
    x = torch.from_numpy(rows[:, :64] / 16)
    for method in ("manual", "autograd"):
        model = test.classify.read_model(out / f"{method}.bin", 120)
        values = x
        for i, (w, b) in enumerate(model):
            weight = torch.tensor(w, dtype=torch.float64).view(-1, len(b))
            values = torch.addmm(torch.tensor(b, dtype=torch.float64), values, weight)
            if i == 0:
                values = values.relu()
        require(bytes(values.argmax(1).tolist()) == labels, "native PyTorch test predictions differ")
    return metrics


def worker(args):
    os.sched_setaffinity(0, {args.cpu})
    os.environ.update(THREADS)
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
    # The order in which the runtime enumerates loaded libraries can vary.
    pools.sort(key=lambda pool: pool["api"])
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    runtime = {
        "cpu": cpu, "affinity": sorted(os.sched_getaffinity(0)), "linux": platform.release(),
        "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__,
        "torch": str(torch.__version__), "threadpoolctl": threadpoolctl.__version__,
        "torch_threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "threads": {key: os.environ[key] for key in THREADS}, "pools": pools,
    }
    require(runtime["torch_threads"] == [1, 1], "unexpected PyTorch threads")
    manifest = {
        "runtime": runtime, "sources_sha256": test.sources(),
        "files_sha256": test.files(args.demo, args.trainer, args.verifier),
    }
    names = order(args.trial)
    times, checks, requests = {}, {}, {}
    result = {"manifest": manifest}
    train = args.demo / "train.csv"
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        folder = Path(scratch)
        for name in names:
            path = folder / f"{name}.bin"
            if name == "tape":
                times[name] = tape(args.demo, path)
            elif name in REQUESTS:
                times[name], requests[name] = packet(args, path, name)
            else:
                times[name] = pytorch(train, path, name, torch, np)
            if name in TRAINERS:
                if name in ("tape", "fit"):
                    require(path.read_bytes() == (args.demo / "digits.bin").read_bytes(),
                            f"{name} did not reproduce the published checkpoint")
                saved = args.output / path.name
                if args.trial == -1:
                    with saved.open("xb") as stream:
                        stream.write(path.read_bytes())
                require(path.read_bytes() == saved.read_bytes(), f"changed {name} checkpoint")
                checks[name] = sha(path)

        # The warm-up retains one model per path for independent, untimed checks.
        if args.trial == -1:
            result["evaluation"] = check_predictions(args.demo, args.output, folder, torch, np)
            result["torch_fit1_sha256"] = check_schedule(train, torch, np)
            lib = Path(torch.__file__).resolve().parent / "lib"
            result["torch_library_sha256"] = {
                name: sha(lib / name) for name in ("libtorch.so", "libtorch_cpu.so", "libc10.so")
            }
    result["sample"] = {
        "order": names, "python_import_and_setup_ns": setup, "times_ns": times,
        "checkpoint_sha256": checks, "request_sha256": requests,
    }
    return result


def collect(args):
    args.output.mkdir(mode=0o700)
    record = {"format": 1, "recipe": test.RECIPE, "samples": []}
    for index in range(-1, args.rounds):
        # A fresh worker lets a shared host release its lock between short trials.
        command = [sys.executable, "-B", Path(__file__).resolve(), args.demo, args.trainer,
                   args.verifier, args.output, "--cpu", str(args.cpu), "--trial", str(index)]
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
                    "changed model bytes")
            record["samples"].append(sample)
        durations = " ".join(f"{k} {v['total'] / 1e9:.3f}" for k, v in sample["times_ns"].items())
        tag = "Warm-up" if index < 0 else f"Round {index + 1}/{args.rounds}"
        print(f"{tag} in seconds  {durations}", flush=True)
    record["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with (args.output / "results.json").open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path, help="completed examples/classify demo directory")
    parser.add_argument("trainer", type=Path, help="pinned train_net verdict executable")
    parser.add_argument("verifier", type=Path, help="pinned verify_net verdict executable")
    parser.add_argument("output", type=Path, help="new directory for measurements and checkpoints")
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--rounds", type=int, default=20, help="positive multiple of 10")
    parser.add_argument("--lock", type=Path, help="optional flock path held for each trial")
    parser.add_argument("--trial", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0) or platform.machine() != "x86_64":
        parser.error("choose an available x86-64 CPU on Linux")
    if args.rounds < 10 or args.rounds % 10:
        parser.error("--rounds must be a positive multiple of 10")
    for key in ("demo", "trainer", "verifier", "output"):
        setattr(args, key, getattr(args, key).resolve())
    if args.trial is None:
        collect(args)
    else:
        print(json.dumps(worker(args), allow_nan=False))


if __name__ == "__main__":
    main()
