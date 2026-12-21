# SPDX-License-Identifier: Apache-2.0
"""Canonical records and write-once local storage shared by the host tools."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

from ._resources import read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_write(destination, data):
    """Publish complete bytes under a new name, preserving any previous file."""
    path = Path(destination)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".boros-", delete=False) as temp:
        tmp = Path(temp.name)
        try:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    if os.name == "nt":
        # Windows has no directory file descriptor for fsync. The data file
        # was synced before linking the new name above.
        return
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def encode(item):
    return (json.dumps(item, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reject_number(text):
    raise ValueError("expected integers or exact encoded binary64 bytes")


def load_record(path, limit=256 * 1024):
    return decode_record(read(path, limit))


def check_depth(value, depth=0):
    require(depth <= 10, "record nesting limit exceeded")
    if isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            check_depth(item, depth + 1)


def decode_record(raw):
    try:
        record = json.loads(raw.decode("ascii"), parse_float=reject_number, parse_constant=reject_number)
        require(isinstance(record, dict), "expected a record object")
        check_depth(record)
        # This rejects duplicate keys, alternate encodings and trailing records.
        require(encode(record) == raw, "expected a canonical Boros record")
    except RecursionError as exc:
        raise ValueError("record nesting limit exceeded") from exc
    return record


def fields(record, *keys):
    require(type(record) is dict and set(record) == set(keys), "unexpected record fields")


def unhex(text, length):
    require(type(text) is str and len(text) == length * 2, f"expected {length} encoded bytes")
    data = bytes.fromhex(text)
    require(data.hex() == text, "expected lowercase hexadecimal bytes")
    return data
