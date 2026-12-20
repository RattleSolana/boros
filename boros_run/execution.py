# SPDX-License-Identifier: Apache-2.0
"""A local worker and a separately built, verdict-matched checker."""

from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from verify.packet import Batch, MAX_LAYER, layer, read
from .signing import digest, require

VERDICT = Path(__file__).resolve().parents[1] / "verify" / "verdict.sha256"


def columns(data, width, start, end):
    """Select complete columns in every row, keeping binary64 bytes intact."""
    return b"".join(data[i + start*8:i + end*8] for i in range(0, len(data), width*8))


def shard(batch, initial, slot, count):
    n, k = batch.outputs, batch.inputs
    start, end = n * slot // count, n * (slot + 1) // count
    width = end - start
    sub_batch = Batch(batch.rows, k, width, batch.features, columns(batch.targets, n, start, end))
    model = b"BOROSLN1" + bytes([k, width]) + columns(initial[10:], n, start, end)
    return sub_batch, model


def join(batch, parts):
    """Interleave each weight row, then the bias row, in ascending slot order."""
    result = bytearray(b"BOROSLN1" + bytes([batch.inputs, batch.outputs]))
    for row in range(batch.inputs + 1):
        for part in parts:
            stride = part[9] * 8
            result.extend(part[10 + row*stride:10 + (row+1)*stride])
    return layer(bytes(result), batch.inputs, batch.outputs)


def table(batch):
    def text(data):
        return [repr(value) for (value,) in struct.iter_unpack("<d", data)]

    x, y = text(batch.features), text(batch.targets)
    k, n = batch.inputs, batch.outputs
    rows = [",".join(x[i*k:(i+1)*k] + y[i*n:(i+1)*n]) for i in range(batch.rows)]
    return ("\n".join(rows) + "\n").encode("ascii")


def train(worker, batch, initial, steps, rate):
    # Only the checked numerical schedule varies. The user selects the local executable.
    worker = Path(worker).resolve(strict=True)
    build = digest(read(worker, 64 << 20))
    with TemporaryDirectory(prefix="boros-assignment-") as tmp:
        (Path(tmp) / "start.bin").write_bytes(initial)
        (Path(tmp) / "batch.csv").write_bytes(table(batch))
        proc = subprocess.run(
            [worker, "resume", "start.bin", "batch.csv", str(steps), repr(rate), "out.bin"],
            cwd=tmp, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=30,
        )
        require(proc.returncode == 0, "local worker failed")
        result = read(Path(tmp) / "out.bin", MAX_LAYER)
    return layer(result, batch.inputs, batch.outputs), build


class Verifier:
    """Only execute a trusted local copy of the exact pinned x86 program."""

    def __init__(self, path):
        self.path = Path(path).resolve(strict=True)
        self.expected = VERDICT.read_text(encoding="ascii").strip()
        self.check_binary()
        sidecar = self.path.with_name(self.path.name + ".verdict")
        if sidecar.exists():
            require(digest(read(sidecar, 4 << 20)) == self.expected, "verdict bytes differ")
        require(not sidecar.with_suffix(".verdict.axioms").exists(), "unexpected axiom list")

    def check_binary(self):
        require(digest(read(self.path, 4 << 20)) == self.expected,
                "verifier differs from the pinned verdict")

    def replay(self, batch, initial, output, steps, rate):
        packet = batch.packet(initial, output, steps, rate)
        self.check_binary()
        proc = subprocess.run([self.path], input=packet, capture_output=True, timeout=30)
        require(proc.returncode == 0 and not proc.stdout and not proc.stderr,
                "Rattle replay rejected the training result")
