# SPDX-License-Identifier: Apache-2.0
"""Run pinned Rattle programs without loading executable code from a model."""

from functools import cache
from pathlib import Path
import os
import sys
import struct
import subprocess

from boros_run.records import digest, require
from verify.packet import layer, read, size

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path("examples/sequential_fit")
PROGRAMS = {
    "dense_net": Path("examples/dense_net"), "dense_predict": Path("examples/dense_predict"),
    "dense_verify": Path("examples/dense_verify"), "dense_diff": Path("examples/dense_diff"),
    "train_net": TARGET / "train_net", "verify_net": TARGET / "verify_net",
    "predict_net": TARGET / "predict_net", "diff_net": TARGET / "diff_net",
    "permutation": Path("examples/permutation"), "indexed_fit": Path("examples/indexed_fit"),
    "indexed_verify_net": Path("examples/indexed_verify_net"),
}


@cache
def check_host():
    require(sys.platform == "linux" and os.uname().machine == "x86_64",
            "the Rattle runtime requires x86-64 Linux")
    cpu = Path("/proc/cpuinfo")
    if cpu.is_file():
        with cpu.open(encoding="ascii", errors="replace") as stream:
            flags = next((line for line in stream if line.startswith("flags")), "")
        require("avx2" in flags.split(), "the Rattle runtime requires AVX2")


def executable(name):
    check_host()
    require(name in PROGRAMS, "unknown runtime")
    pin = ROOT / PROGRAMS[name] / "verdict.sha256"
    if os.environ.get("BOROS_BIN_DIR"):
        path = Path(os.environ["BOROS_BIN_DIR"]) / name
    elif (ROOT / "runtime").is_dir():
        path = ROOT / "runtime" / name
    else:
        path = ROOT / "bazel-bin" / PROGRAMS[name] / name
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"{name} unavailable. Run sh scripts/build-runtime.sh \"$RATTLE\" first")
    expected = pin.read_text(encoding="ascii").strip()
    require(digest(read(path, 4 << 20)) == expected, f"{name} does not match the pinned verdict")
    verdict = path.with_suffix(".verdict")
    if verdict.exists():
        require(digest(read(verdict, 4 << 20)) == expected, f"{name} verdict differs")
    require(not path.with_suffix(".verdict.axioms").exists(), "unexpected axiom list")
    return path.resolve(strict=True)


def invoke(path, request):
    try:
        run = subprocess.run([path], input=request, capture_output=True, timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{path.name} exceeded 300 seconds") from exc
    if run.returncode == 1:
        raise ValueError(f"{path.name} rejected the request or numerical result")
    require(run.returncode == 0 and not run.stderr, f"{path.name} failed, status {run.returncode}")
    return run.stdout


def layers(data, widths):
    pos = 0
    for k, n in zip(widths, widths[1:]):
        end = pos + size(k, n)
        layer(data[pos:end], k, n)
        pos = end
    require(len(data) == pos, "unexpected bytes after final layer")
    return data


def permutation(rows, epochs, seed):
    """Return one fixed-width array of little-endian u16 row indices per epoch."""
    data = invoke(executable("permutation"), struct.pack("<4sHHI", b"PRM1", rows, epochs, seed))
    require(len(data) == 2 * rows * epochs, "unexpected permutation size")
    return data


def execute(initial, widths, dataset, phases, start_epoch=0, *, claim=None, differences=False,
            expanded=False):
    """Pass exact result bytes between chunks. Only the final replay needs a claim."""
    current = initial
    remaining = sum(p.updates(dataset.count) for p in phases)
    # Encode repeated visits once when the full schedule fits one indexed request.
    if not differences and not expanded and dataset.prefer_indexed(phases, remaining):
        if claim is not None:
            request = dataset.replay_indexed(initial, len(widths) - 1, phases, start_epoch, claim)
            result = invoke(executable("indexed_verify_net"), request)
            require(not result, "unexpected indexed verifier output")
            return claim
        request = dataset.indexed(initial, len(widths) - 1, phases, start_epoch, permutation)
        return layers(invoke(executable("indexed_fit"), request), widths)
    trainer = None
    for count, frames in dataset.chunks(phases, start_epoch):
        remaining -= count
        header = struct.pack("<BBH", len(widths)-1, 0, count)
        if claim is not None and remaining == 0:
            if differences:
                packet = struct.pack("<4sI", b"DIF1", len(claim)) + claim
                mask = invoke(executable("diff_net"), packet + b"FIT1" + header + current + frames)
                require(len(mask) == len(claim), "unexpected difference mask size")
                return mask
            result = invoke(executable("verify_net"), b"SEQ1" + header + current + frames + claim)
            require(not result, "unexpected verifier output")
            return claim
        if trainer is None:
            trainer = executable("train_net")
        current = layers(invoke(trainer, b"FIT1" + header + current + frames), widths)
    require(remaining == 0 and claim is None, "incomplete batch schedule")
    return current


def predict(model, features):
    binary = executable("predict_net")
    scores = []
    k, n = model.widths[0], model.widths[-1]
    for start in range(0, len(features), 64):
        chunk = features[start:start+64]
        header = struct.pack("<4s4B", b"PRD1", len(model.widths)-1, len(chunk), k, 0)
        data = invoke(binary, header + b"".join(chunk) + model.parameters)
        require(len(data) == len(chunk) * n * 8, "unexpected prediction size")
        scores.extend(list(row) for row in struct.iter_unpack(f"<{n}d", data))
    return scores
