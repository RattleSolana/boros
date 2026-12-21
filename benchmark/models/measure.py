#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU training on successive Optdigits and causal digit-reversal minibatches."""

import argparse
from contextvars import copy_context
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import platform
import struct
from time import perf_counter_ns

from workload import (
    ATOL, CASES, METHODS, SETUP, THREADS, UPDATES, digest, orders, report, sources,
)

import boros as b
from boros_run.records import require, unique_write
from examples.graph_train.replay import schedule


def counterpart(name, initial):
    import torch
    from torch import nn

    class Reverse(nn.Module):
        def __init__(self):
            super().__init__()
            self.token = nn.Embedding(11, 32)
            self.position = nn.Embedding(12, 32)
            layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, nn.LayerNorm(32), enable_nested_tensor=False)
            self.head = nn.Linear(32, 10)
            self.positions = torch.arange(12)
            self.mask = torch.ones((12, 12), dtype=torch.bool).triu(1)

        def forward(self, tokens):
            x = self.token(tokens) + self.position(self.positions)
            return self.head(self.encoder(x, mask=self.mask, is_causal=True))

    model = Reverse() if name == "sequence" else nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Dropout(0.),
        nn.Linear(16*4*4, 10),
    )
    model.load_state_dict({k: torch.from_numpy(v.numpy()) for k, v in initial.items()}, strict=True)
    return model


def raw(tensor):
    return tensor.detach().numpy().tobytes()


def prepare(name, archive):
    import torch

    spec = CASES[name]
    model, opt, stream, limit = next(schedule(name, archive))
    settings = dict(opt.param_groups[0])
    del settings["params"]
    settings["betas"] = list(settings["betas"])
    require(settings == spec["adamw"] and limit == spec["max_grad_norm"], "changed optimizer")
    for module in model.modules():
        if isinstance(module, b.nn.Dropout):
            module.p = 0.
        if isinstance(module, b.nn.MultiheadAttention):
            module.dropout = 0.
    initial = model.state_dict()
    names = tuple(initial)
    torch.manual_seed(spec["seed"])
    ref = counterpart(name, initial)
    weights = b"".join(raw(v) for v in initial.values())
    require(len(weights) == 8 * spec["parameters"], "wrong parameter count")
    require(weights == b"".join(raw(ref.get_parameter(k)) for k in names), "initial models differ")
    # The ninth shuffled batch is used only for a final forward pass.
    batches = list(islice(stream, UPDATES + 1))
    require(len(batches) == UPDATES + 1, "incomplete input window")
    inputs, converted = sha256(), []
    for x, y in batches:
        require(len(x) == len(y) == spec["batch_size"], "wrong batch size")
        inputs.update(raw(x))
        inputs.update(raw(y))
        tx = torch.from_numpy(x.numpy())
        if name == "sequence":
            tx = tx.long()
        ty = torch.from_numpy(y.numpy()).long()
        require(raw(x) == raw(tx.double()) and raw(y) == raw(ty.double()), "batch conversion differs")
        converted.append((tx, ty))
    return names, {b: (model, batches), torch: (ref, converted)}, inputs.hexdigest(), digest(weights)


def state(model, opt, names, step):
    params, slots = dict(model.named_parameters()), opt.state
    require(params.keys() == set(names) and slots.keys() == set(params.values()),
            "missing parameter or optimizer slot")
    groups = []
    for key in names:
        p = params[key]
        s = slots[p]
        require(float(s["step"]) == step, "wrong optimizer step")
        groups.append((raw(p), raw(s["exp_avg"]), raw(s["exp_avg_sq"])))
    return groups


def train(method, spec, names, data, *, timed=False, observe=False):
    import torch

    lib = torch if method.startswith("torch") else b
    template, batches = data[lib]
    model = deepcopy(template).train()
    options = dict(spec["adamw"])
    options["betas"] = tuple(options["betas"])
    if method == "torch_fused":
        options["fused"] = True
    opt = lib.optim.AdamW(model.parameters(), **options)
    limit = spec["max_grad_norm"]
    inputs, probe = batches[:-1], batches[-1][0]
    trace, checks, losses = None, [], []

    def loss(logits, y):
        scores = logits if y.ndim == 1 else logits.transpose(1, 2)
        return lib.nn.functional.cross_entropy(scores, y, ignore_index=-100)

    start = perf_counter_ns() if timed else None
    if method == "boros_run":
        trace = opt.run((loss(model(x), y) for x, y in inputs), max_grad_norm=limit)
        losses = trace.losses
    else:
        for i, (x, y) in enumerate(inputs, 1):
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            objective = loss(logits, y)
            if observe:
                before = raw(logits)
            objective.backward()
            if limit is not None:
                norm = lib.nn.utils.clip_grad_norm_(model.parameters(), limit)
                if observe:
                    before += struct.pack("<d", norm.item())
            opt.step()
            losses.append(objective.item())
            if observe:
                checks.append(before + b"".join(b"".join(t) for t in state(model, opt, names, i)))
    ns = perf_counter_ns() - start if timed else None

    weights = state(model, opt, names, UPDATES)
    result = {"losses": struct.pack(f"<{UPDATES}d", *losses)}
    for key, tensors in zip(("parameters", "exp_avg", "exp_avg_sq"), zip(*weights, strict=True), strict=True):
        result[key] = b"".join(tensors)
    with lib.no_grad():
        outputs = model.eval()(probe)
        require(list(outputs.shape) == spec["probe_shape"], "wrong probe size")
        result["logits"] = raw(outputs)
    if trace is not None:
        packed = result["losses"] + b"".join(b"".join(t) for t in weights)
        require(trace.result == packed, "replay claim differs from public optimizer state")
    return ns, result, trace, checks


def compare(actual, reference):
    import numpy as np

    observed = np.frombuffer(actual, dtype="<f8")
    expected = np.frombuffer(reference, dtype="<f8")
    require(observed.shape == expected.shape and np.isfinite(observed).all(), "invalid result")
    error = float(np.max(np.abs(observed - expected)))
    require(error < ATOL, f"maximum absolute error {error} exceeds {ATOL}")
    return error


def replay(trace, count, limit):
    header = struct.unpack_from("<4sHHBBd", trace.request)
    require(header == (b"GTR1", count, UPDATES, 2, 0, limit if limit else -1.),
            "unexpected training schedule")
    trace.verify()
    edited = trace.result[:-1] + bytes([trace.result[-1] ^ 1])
    difference = trace.difference(edited)
    require(difference and difference.field == "exp_avg_sq" and difference.xor == 1
            and difference.offset == len(edited)-1, "replay missed an altered second moment")
    return {"request_sha256": trace.request_sha256, "result_sha256": digest(trace.result),
            "request_bytes": len(trace.request), "result_bytes": len(trace.result),
            "verified": True, "changed_byte": difference.offset}


def check_cpu(cpu):
    require(os.sched_getaffinity(0) == {cpu}, "wrong benchmark affinity")
    children = Path("/proc/thread-self/children").read_text().split()
    require(len(children) == 1 and os.sched_getaffinity(int(children[0])) == {cpu},
            "expected one graph worker on the same CPU")


def measure(name, archive, blocks, cpu, isolated):
    spec = CASES[name]
    names, data, inputs, initial = prepare(name, archive)
    samples, results, errors, steps = [], {}, {}, {}
    # Inspect every individual AdamW update and pre-update logit outside all timers.
    for method in METHODS:
        _, values, trace, checks = train(method, spec, names, data, observe=True)
        if method == "boros_step":
            reference, progress = values, checks
        errors[method] = {k: compare(v, reference[k]) for k, v in values.items()}
        if method == "boros_run":
            require(values == reference, "Boros training paths differ")
            recorded = trace
        else:
            steps[method] = [compare(v, r) for v, r in zip(checks, progress, strict=True)]
        results[method] = values

    # Replay the single distinct assignment using the standalone verifier.
    verified = isolated.run(replay, recorded, len(names), spec["max_grad_norm"])

    def sample(method, timed):
        ns, values, trace, _ = train(method, spec, names, data, timed=timed)
        require(values == results[method], f"{method} training changed")
        if method == "boros_run":
            require(trace == recorded, "training request or claim changed")
        return ns

    # Warm the same loop that is measured, with intermediate observations disabled.
    for method in METHODS:
        sample(method, False)
    check_cpu(cpu)
    for order in orders(blocks):
        row = {method: sample(method, True) for method in order}
        require(all(ns > 0 for ns in row.values()), "invalid timing sample")
        samples.append(row)
    check_cpu(cpu)
    return {
        "batches_sha256": inputs, "initial_sha256": initial, "replay": verified,
        "losses": {m: struct.unpack(f"<{UPDATES}d", r["losses"]) for m, r in results.items()},
        "output_sha256": {m: {k: digest(v) for k, v in r.items()} for m, r in results.items()},
        "max_absolute_error": errors, "step_max_absolute_error": steps, "rounds_ns": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="local UCI Optdigits ZIP")
    parser.add_argument("--cpu", required=True, type=int, help="available logical CPU")
    parser.add_argument("--out", required=True, type=Path, help="new report file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="check both jobs without timing")
    mode.add_argument("--blocks", type=int, choices=range(1, 11), default=3,
                      help="four counterbalanced rounds per block")
    args = parser.parse_args()
    require(args.archive.is_file(), "missing local Optdigits archive")
    require(not args.out.exists() and args.out.parent.is_dir(), "choose an unused output path")
    for key in THREADS:
        require(os.environ.get(key) == "1", f"set {key}=1")
    os.sched_setaffinity(0, {args.cpu})
    import numpy as np
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "expected one thread")
    cpu = next(r.split(":", 1)[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines()
               if r.startswith("model name"))
    blocks = 0 if args.check_only else args.blocks
    meta = {
        "cpu": cpu, "logical_cpu": args.cpu, "threads": {k: os.environ[k] for k in THREADS},
        "torch_intraop": torch.get_num_threads(), "torch_interop": torch.get_num_interop_threads(),
        "python": platform.python_version(), "boros": b.__version__, "numpy": np.__version__,
        "torch": torch.__version__, "torch_mkl": torch.backends.mkl.is_available(),
        "source_sha256": sources(),
        "program_sha256": {k: digest(b.runtime.executable(k).read_bytes())
                           for k in ("graph_session", "graph_train")},
    }
    record = {"setup": SETUP, "environment": meta, "blocks": blocks, "cases": {}}
    isolated = copy_context()
    with b.session():
        for name in CASES:
            case = measure(name, args.archive, blocks, args.cpu, isolated)
            record["cases"][name] = case
            report(name, case)
    data = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
    unique_write(args.out, data)
    print("Report SHA-256", digest(data))


if __name__ == "__main__":
    main()
