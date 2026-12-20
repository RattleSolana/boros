# SPDX-License-Identifier: Apache-2.0
"""Encode the Optdigits IDX1 request and audit its expansion with a scalar reader."""

import hashlib
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "digits"))
sys.path.insert(0, str(ROOT / "examples/sequential_fit"))
import comparison as baseline
from comparison import require, sha
import digits as recipe

INDEXED = ROOT / "examples/indexed_fit"
FIT_BYTES, FIT_SHA = baseline.REQUESTS["fit"]
IDX_BYTES = 3291248
IDX_SHA = "7ffded83b2c590b04e9296259fd7febbf87392845857b847f52b54f661876a66"
SCORES_SHA = "c224a36ebe0ba1d4b8edf7fda58ba117f012a7b56939909e804e1fcff0fd7337"
METHODS = ("fit", "tape", "manual", "autograd", "indexed")


def request(training, out):
    """Pack each feature and target row once, then refer to it by a 16-bit index."""
    with training.open("rb") as stream:
        csv = stream.read(1 << 20)
    require(hashlib.sha256(csv).hexdigest() == recipe.TRAIN_SHA256, "wrong training split")
    out.write(struct.pack("<4sBBHHBB", b"IDX1", 2, 0, recipe.UPDATES, recipe.ROWS, 64, 10))
    out.write(b"".join(recipe.initial()))
    targets = [struct.pack("<10d", *(j == label for j in range(10))) for label in range(10)]
    for line in csv.splitlines():
        *pixels, label = map(int, line.split(b","))
        out.write(struct.pack("<64d", *(p / 16 for p in pixels)))
        out.write(targets[label])
    for epoch in range(recipe.EPOCHS):
        order = recipe.permutation(epoch)
        for start in range(0, len(order), recipe.BATCH):
            ids = order[start:start + recipe.BATCH]
            out.write(struct.pack(f"<BBd{len(ids)}H", len(ids), 0, 0.0625 / len(ids), *ids))


def inspect(data):
    """Rebuild the exact FIT1 byte sequence, without allocating another 272 MB."""
    require(len(data) == IDX_BYTES, "wrong IDX1 size")
    fields = struct.unpack_from("<4sBBHHBB", data)
    require(fields == (b"IDX1", 2, 0, 7200, 3823, 64, 10), "wrong IDX1 header")
    model_end = 12 + 38500
    table_end = model_end + 3823 * 592
    features, targets = [], []
    for start in range(model_end, table_end, 592):
        features.append(data[start:start + 512])
        targets.append(data[start + 512:start + 592])
    expanded = hashlib.sha256(struct.pack("<4sBBH", b"FIT1", 2, 0, 7200))
    expanded.update(data[12:model_end])
    pos = table_end
    for _ in range(120):
        seen = set()
        for step in range(60):
            rows, reserved, rate = struct.unpack_from("<BBd", data, pos)
            require(rows == (47 if step == 59 else 64) and reserved == 0, "wrong batch shape")
            require(rate == 0.0625 / rows, "wrong batch rate")
            pos += 10
            ids = struct.unpack_from(f"<{rows}H", data, pos)
            pos += 2 * rows
            require(max(ids) < 3823, "out-of-range row index")
            seen.update(ids)
            expanded.update(struct.pack("<BBBBd", rows, 64, 10, 0, rate))
            expanded.update(b"".join(features[i] for i in ids))
            expanded.update(b"".join(targets[i] for i in ids))
        # IDX1 allows repeated indices. This particular recipe uses each row once per epoch.
        require(len(seen) == 3823, "unexpected duplicate or missing training row")
    require(pos == len(data), "trailing bytes")
    require(expanded.hexdigest() == FIT_SHA, "IDX1 expansion differs from FIT1")
    require(hashlib.sha256(data).hexdigest() == IDX_SHA, "IDX1 bytes changed")
    return {
        "expanded_fit_sha256": expanded.hexdigest(),
        "table_sha256": hashlib.sha256(data[model_end:table_end]).hexdigest(),
        "updates_sha256": hashlib.sha256(data[table_end:]).hexdigest(),
    }


def sizes():
    return {
        "fit": {"header": 8, "layers": 38500, "values": 120 * 3823 * 74 * 8,
                "batch_headers": 7200 * 12, "indices": 0},
        "indexed": {"header": 12, "layers": 38500, "values": 3823 * 74 * 8,
                    "batch_headers": 7200 * 10, "indices": 120 * 3823 * 2},
    }


def pins():
    return {
        target.name: (target / "verdict.sha256").read_text().strip()
        for target in (INDEXED, baseline.SEQ / "train_net", baseline.SEQ / "predict_net")
    }


def sources():
    files = {name: digest for name, digest in baseline.sources().items()
             if not name.startswith("examples/sequential_fit/verify_net/")}
    paths = [HERE / "compare.py", HERE / "packet.py"]
    for folder in (INDEXED, baseline.SEQ / "predict_net"):
        paths.extend(
            p for p in folder.rglob("*")
            if p.suffix in (".rt", ".antt") or p.name in ("BUILD.bazel", "verdict.sha256")
        )
    files.update({str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)})
    return files
