# SPDX-License-Identifier: Apache-2.0
"""Data-only SafeTensors exchange for Boros' bounded CPU floating-point subset."""

from array import array
from collections.abc import Mapping
import json
import math
import struct

from boros_run.records import digest, fields, read, require, unhex, unique_write
from .data import LIMIT, integer
from .tensor import Tensor, _shape

_MAX_HEADER = 4 << 20
_MAX_DATA = 256 << 20
_MAX_TENSORS = 16384
_WIDTH = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}


def _object(pairs):
    fields = {}
    for k, v in pairs:
        require(k not in fields, "duplicate SafeTensors field")
        fields[k] = v
    return fields


def _text(s):
    if type(s) is not str:
        return False
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _name(key):
    require(_text(key) and key and key != "__metadata__" and len(key) <= 1024,
            "invalid tensor name")


def _metadata(meta):
    require(type(meta) is dict and all(_text(k) and _text(v) for k, v in meta.items()),
            "metadata must contain string keys and values")


def _serialize(tensors, metadata=None):
    require(isinstance(tensors, Mapping) and 0 < len(tensors) <= _MAX_TENSORS,
            "expected a nonempty mapping of named tensors")
    header, buffers = {}, []
    if metadata is not None:
        _metadata(metadata)
        header["__metadata__"] = metadata
    for name in tensors:
        _name(name)
    start = 0
    for name in sorted(tensors):
        t = tensors[name]
        require(isinstance(t, Tensor), "expected a Boros tensor")
        end = start + 8*t.numel()
        require(end <= _MAX_DATA, "tensor data exceeds 256 MiB")
        header[name] = {"dtype": "F64", "shape": list(t.shape), "data_offsets": [start, end]}
        buffers.append(t._node.read())
        start = end
    raw = json.dumps(header, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    require(len(raw) <= _MAX_HEADER, "SafeTensors header exceeds 4 MiB")
    return b"".join([struct.pack("<Q", len(raw)), raw, *buffers])


def _widen(dtype, data):
    if dtype == "F64":
        out = data
    else:
        if dtype == "BF16":
            # Insert zero low significand bits, giving the exact binary32 value.
            values = (struct.unpack("<f", b"\0\0" + w)[0] for w, in struct.iter_unpack("2s", data))
        else:
            values = (v for v, in struct.iter_unpack("<f" if dtype == "F32" else "<e", data))
        out = array("d", values).tobytes()
    require(all(abs(x) <= LIMIT for x in memoryview(out).cast("d")),
            "non-finite or out-of-range tensor")
    return out


def _deserialize(raw, *, exact=False):
    require(len(raw) >= 10, "incomplete SafeTensors header")
    length, = struct.unpack_from("<Q", raw)
    require(2 <= length <= _MAX_HEADER and 8+length <= len(raw) and raw[8:9] == b"{",
            "invalid SafeTensors header length or prefix")
    try:
        header = json.loads(raw[8:8+length].decode("utf-8"), object_pairs_hook=_object)
    except (RecursionError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid SafeTensors header") from exc
    meta = header.pop("__metadata__", {})
    _metadata(meta)
    require(0 < len(header) <= _MAX_TENSORS, "invalid tensor count")
    ranges = []
    total = 0
    for name, entry in header.items():
        _name(name)
        fields(entry, "dtype", "shape", "data_offsets")
        dtype = entry["dtype"]
        require(type(dtype) is str and dtype in _WIDTH and (not exact or dtype == "F64"),
                "unsupported tensor dtype")
        require(type(entry["shape"]) is list, "missing tensor dimensions")
        shape = _shape(entry["shape"])
        offsets = entry["data_offsets"]
        require(type(offsets) is list and len(offsets) == 2, "invalid data offsets")
        start, end = (integer("tensor offset", v, 0, _MAX_DATA) for v in offsets)
        n = math.prod(shape)
        require(end-start == n*_WIDTH[dtype], "shape disagrees with data offsets")
        total += n*8
        require(total <= _MAX_DATA, "expanded tensor data exceeds 256 MiB")
        ranges.append((start, end, name, shape, dtype))
    ranges.sort()
    pos = 0
    for start, end, *_ in ranges:
        require(pos == start, "overlapping or missing tensor data")
        pos = end
    base = 8 + length
    require(base + pos == len(raw), "short or trailing tensor data")
    return {name: Tensor._leaf(shape, _widen(dtype, raw[base+start:base+end]))
            for start, end, name, shape, dtype in ranges}, meta


def _read(path, expect):
    raw = read(path, 8 + _MAX_HEADER + _MAX_DATA)
    if expect is not None:
        unhex(expect, 32)
        require(digest(raw) == expect, "file differs from expected SHA-256")
    return raw


def save_file(tensors, filename, metadata=None):
    """Write named tensors as binary64. Return the SHA-256 of the new file."""
    data = _serialize(tensors, metadata)
    unique_write(filename, data)
    return digest(data)


def load_file(filename, *, expect=None):
    """Read F64, F32, F16 or BF16, widening to binary64 on the CPU."""
    return _deserialize(_read(filename, expect))[0]


def save_model(model, filename, metadata=None):
    return save_file(model.state_dict(), filename, metadata)


def load_model(model, filename, *, strict=True, expect=None):
    """Validate all names and dimensions before publishing the first value."""
    return model.load_state_dict(load_file(filename, expect=expect), strict=strict)
