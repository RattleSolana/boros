#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check IDX bounds and archive identity. Optionally verify a reproduced MNIST run."""

from argparse import ArgumentParser
import gzip
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boros import datasets, load
from boros_run.records import digest, require


def reject(call):
    try:
        call()
    except (ValueError, OSError):
        return
    raise AssertionError("invalid data accepted")


def reader():
    labels = struct.pack(">2I2B", 2049, 2, 1, 9)
    images = struct.pack(">4I", 2051, 2, 28, 28) + bytes(range(28))*56
    for raw, is_image in [(labels, False), (images, True)]:
        view = datasets._idx(gzip.compress(raw), 2, is_image)
        assert view.readonly and view.shape == ((2, 784) if is_image else (2,))
        for data in (raw[:-1], raw+b"x", b"\xff"+raw[1:]):
            reject(lambda: datasets._idx(gzip.compress(data), 2, is_image))
    reject(lambda: datasets._idx(gzip.compress(labels[:-1]+b"\x0a"), 2, False))
    with TemporaryDirectory() as directory:
        root = Path(directory)
        reject(lambda: datasets.mnist(root))
        valid = gzip.compress(images)
        path = root/"example"
        with patch.dict(datasets.MNIST, example=digest(valid)):
            with patch.object(datasets, "urlopen", side_effect=[BytesIO(b"bad"), BytesIO(valid)]):
                assert datasets._archive(root, path.name, True) == valid
            path.write_bytes(b"altered")
            with patch.object(datasets, "urlopen", side_effect=AssertionError("unexpected network")):
                reject(lambda: datasets._archive(root, path.name, True))
                assert path.read_bytes() == b"altered"
    print("MNIST dimensions, labels, bounded decoding, pinned downloads and offline checks passed")


def verify(directory, data):
    record = json.loads((ROOT/"examples/mnist/evidence.json").read_bytes())
    require((directory/"evidence.json").read_bytes() == (ROOT/"examples/mnist/evidence.json").read_bytes(),
            "reproduced evidence differs")
    first = load(directory/"first.bnet", expect=record["first_head"])
    final = load(directory/"trained.bnet", expect=record["trained_head"])
    changed = load(directory/"deliberately-wrong.bnet")
    assert final.updates == 5628 and first.epochs == 4 and final.epochs == 12
    require(digest(final.parameters) == record["parameter_sha256"], "parameters differ")
    require(digest(final.state_bytes) == record["state_sha256"], "optimizer state differs")
    require(final.parameters == changed.parameters, "edited inference parameters differ")
    mask = bytes(a ^ b for a, b in zip(final.state_bytes, changed.state_bytes, strict=True))
    require(mask == bytes(len(mask)-8)+b"\x01"+bytes(7), "unexpected bit edit")
    require(digest(mask) == record["delta"]["mask_sha256"], "mask digest differs")
    training = datasets.mnist(data)
    require(final.verify(*training), "arithmetic replay failed")
    x, y = datasets.mnist(data, train=False)
    scores = final.scores(x)
    encoded = b"".join(struct.pack("<10d", *p) for p in scores)
    require(digest(encoded) == record["test_scores_sha256"], "score digest differs")
    labels = [max(range(10), key=p.__getitem__) for p in scores]
    require(sum(a == b for a, b in zip(labels, y, strict=True)) == record["correct"] == 9800,
            "test count differs")
    print("MNIST reproduced and replayed. The independent host count is 9,800 of 10,000")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--data", type=Path)
    opts = parser.parse_args()
    if bool(opts.run) != bool(opts.data):
        parser.error("provide --run with --data")
    reader()
    if opts.run:
        verify(opts.run, opts.data)
