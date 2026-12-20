#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure shuffling inside complete Optdigits fits on one logical CPU."""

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
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as exp
from experiment import FAST, baseline, digits, indexed, packet, require, sha
from boros import Sequential, data, runtime


def batches(x, y, torch, np):
    # Pay for the helper and conversion once in each accelerated PyTorch fit.
    raw = runtime.permutation(3823, 120, 1709)
    ids = np.frombuffer(raw, dtype="<u2").astype(np.int64).reshape(120, 3823)
    for rows in torch.from_numpy(ids):
        xs = x.index_select(0, rows).split(64)
        ys = y.index_select(0, rows).split(64)
        yield [(a, b, 0.0625 / len(a)) for a, b in zip(xs, ys, strict=True)]


def check_schedule(train, torch, np):
    params, x, y = digits.torch_inputs(train, torch, np)
    h = hashlib.sha256(struct.pack("<4sBBH", b"FIT1", 2, 0, 7200))
    h.update(digits.layers(params))
    for group in batches(x, y, torch, np):
        for a, b, rate in group:
            h.update(struct.pack("<BBBBd", len(a), 64, 10, 0, rate))
            h.update(a.numpy())
            h.update(b.numpy())
    require(h.hexdigest() == packet.FIT_SHA, "different PRM1 PyTorch schedule")
    return h.hexdigest()


def accelerated(name, train, path, torch, np):
    """Record actual request bytes and subprocess boundaries without changing the SDK."""
    invoke = runtime.invoke
    calls = []

    def timed(binary, request):
        begin = clock()
        response = invoke(binary, request)
        duration = clock() - begin
        calls.append((binary.name, request, response, duration))
        return response

    updates = 0
    with patch.object(runtime, "invoke", timed):
        start = clock()
        if name == "sdk":
            x, y = data.csv_training(train, 10, True)
            model = Sequential(64, 64, 10, scale=16, classifier=True)
            fitted = model.fit(x, y, epochs=120, lr=0.0625)
        else:
            params, x, y = digits.torch_inputs(train, torch, np)
            update = digits.explicit
            if name == "prm_autograd":
                update = digits.reverse_mode
                for p in params:
                    p.requires_grad_()
            for group in batches(x, y, torch, np):
                ready = clock()
                update(params, group, torch)
                updates += clock() - ready
        done = clock()
        with path.open("xb") as output:
            layers = fitted.parameters if name == "sdk" else digits.layers(params)
            output.write(baseline.ENVELOPE + layers)
        end = clock()

    # Digest only after the timer stops. The SDK's normal executable checks stay timed.
    expected = ["permutation", "indexed_fit"] if name == "sdk" else ["permutation"]
    require([call[0] for call in calls] == expected, "unexpected SDK dispatch")
    _, request, response, shuffle = calls[0]
    digest = hashlib.sha256(response).hexdigest()
    require(request == exp.REQUEST and len(response) == exp.SIZE and digest == exp.OUTPUT_SHA,
            "wrong PRM1 input or output")
    packet_digest = None
    if name == "sdk":
        _, raw, trained, updates = calls[1]
        packet_digest = hashlib.sha256(raw).hexdigest()
        require(len(raw) == packet.IDX_BYTES and packet_digest == packet.IDX_SHA,
                "different SDK IDX1 packet")
        require(trained == layers and fitted.epochs == 120 and fitted.updates == 7200,
                "wrong SDK model")
    stage = "executable" if name == "sdk" else "updates"
    return {"prepare": done - start - shuffle - updates, "permutation": shuffle,
            stage: updates, "write": end - done, "total": end - start}, digest, packet_digest


def worker(args):
    os.sched_setaffinity(0, {args.cpu})
    os.environ.update(baseline.THREADS)
    os.environ["BOROS_BIN_DIR"] = str(args.binaries)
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
    host = {
        "cpu": cpu, "affinity": sorted(os.sched_getaffinity(0)), "linux": platform.release(),
        "machine": platform.machine(), "python": platform.python_version(), "numpy": np.__version__,
        "torch": str(torch.__version__), "threadpoolctl": threadpoolctl.__version__,
        "torch_threads": [torch.get_num_threads(), torch.get_num_interop_threads()],
        "threads": {key: os.environ[key] for key in baseline.THREADS},
        "pools": sorted(pools, key=lambda p: p["api"]),
    }
    require(host["torch_threads"] == [1, 1], "unexpected PyTorch threads")
    manifest = {"runtime": host, "files_sha256": indexed.inputs(args),
                "sources_sha256": packet.sources(), "additional_sources_sha256": exp.sources(),
                "permutation_sha256": sha(runtime.executable("permutation"))}
    result = {"manifest": manifest}
    order = exp.order(args.trial)
    train = args.demo / "train.csv"
    published = (args.demo / "digits.bin").read_bytes()
    times, hashes, requests, shuffles = {}, {}, {}, {}
    with tempfile.TemporaryDirectory(dir=args.output) as scratch:
        folder = Path(scratch)
        for name in order:
            path = folder / f"{name}.bin"
            if name in FAST:
                times[name], shuffles[name], digest = accelerated(name, train, path, torch, np)
                if digest is not None:
                    requests[name] = digest
            elif name == "indexed":
                times[name], raw = indexed.indexed(args, path)
                requests[name] = hashlib.sha256(raw).hexdigest()
            elif name == "fit":
                times[name], requests[name] = digits.packet(args, path, "fit")
            elif name == "tape":
                times[name] = digits.tape(args.demo, path)
            else:
                times[name] = digits.pytorch(train, path, name, torch, np)
            saved = path.read_bytes()
            if name in ("fit", "indexed", "sdk", "tape"):
                require(saved == published, f"changed {name} model")
            retained = args.output / path.name
            if args.trial == -1:
                with retained.open("xb") as stream:
                    stream.write(saved)
            require(saved == retained.read_bytes(), f"unstable {name} model")
            hashes[name] = sha(path)
        for fast, regular in FAST.items():
            require((folder / f"{fast}.bin").read_bytes() == (folder / f"{regular}.bin").read_bytes(),
                    f"changed checkpoint with PRM1 in {fast}")
        if args.trial == -1:
            result["expansion"] = packet.inspect(raw)
            result["torch_fit1_sha256"] = digits.check_schedule(train, torch, np)
            result["prm_torch_fit1_sha256"] = check_schedule(train, torch, np)
            result["evaluation"] = digits.check_predictions(args.demo, args.output, folder, torch, np)
            result["native_scores"] = indexed.check_scores(args.predictor, args.demo, args.output, torch, np)
            lib = Path(torch.__file__).resolve().parent / "lib"
            result["torch_library_sha256"] = {
                name: sha(lib / name) for name in ("libtorch.so", "libtorch_cpu.so", "libc10.so")
            }
    result["sample"] = {
        "order": order, "python_import_and_setup_ns": setup, "times_ns": times,
        "checkpoint_sha256": hashes, "request_sha256": requests, "permutation_output_sha256": shuffles,
    }
    return result


def collect(args):
    indexed.inputs(args)
    args.output.mkdir(mode=0o700)
    record = {"format": 1, "recipe": baseline.RECIPE, "request_bytes": packet.sizes(),
              "prm_request_hex": exp.REQUEST.hex(), "prm_response_bytes": exp.SIZE, "samples": []}
    for index in range(-1, args.rounds):
        command = [sys.executable, "-B", Path(__file__).resolve(), args.demo, args.binaries, args.output,
                   "--cpu", str(args.cpu), "--trial", str(index)]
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
    with (args.output / "results.json").open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("demo", type=Path, help="completed examples/classify demo directory")
    cli.add_argument("binaries", type=Path, help="directory of pinned runtime executables")
    cli.add_argument("output", type=Path, help="new directory for measurements and checkpoints")
    cli.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    cli.add_argument("--rounds", type=int, default=24, help="positive multiple of eight")
    cli.add_argument("--lock", type=Path, help="optional flock path held for one trial at a time")
    cli.add_argument("--trial", type=int, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.cpu not in os.sched_getaffinity(0) or platform.machine() != "x86_64":
        cli.error("choose an available x86-64 CPU on Linux")
    if args.rounds < 8 or args.rounds % 8:
        cli.error("--rounds must be a positive multiple of eight")
    for key in ("demo", "binaries", "output"):
        setattr(args, key, getattr(args, key).resolve())
    args.indexed = args.binaries / "indexed_fit"
    args.trainer = args.binaries / "train_net"
    args.predictor = args.binaries / "predict_net"
    if args.trial is None:
        collect(args)
    else:
        print(json.dumps(worker(args), allow_nan=False))


if __name__ == "__main__":
    main()
