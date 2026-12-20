# SPDX-License-Identifier: Apache-2.0
"""Canonical signed records and write-once local storage for Boros runs."""

import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from verify.packet import read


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


def key_id(key):
    return key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ).hex()


def generate(directory):
    """Keep the private key local. Only public.hex goes to other participants."""
    directory = Path(directory)
    directory.mkdir(mode=0o700)
    key = Ed25519PrivateKey.generate()
    unique_write(directory / "signing.boros.key", key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ))
    identity = key_id(key)
    unique_write(directory / "public.hex", (identity + "\n").encode("ascii"))
    return identity


def private_key(directory):
    path = Path(directory) / "signing.boros.key"
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and
            info.st_mode & 0o077 == 0, "use an owner-only signing key")
    key = serialization.load_pem_private_key(read(path, 4096), password=None)
    require(isinstance(key, Ed25519PrivateKey), "expected an Ed25519 signing key")
    require(key_id(key) == public_id(path.with_name("public.hex")), "key pair mismatch")
    return key


def public_id(file):
    text = read(file, 128).decode("ascii").strip()
    unhex(text, 32)
    return text


def message(kind, body):
    return b"Boros/Linear/v1\0" + kind.encode("ascii") + b"\0" + encode(body)


def sign(key, kind, body):
    return {"body": body, "signature": key.sign(message(kind, body)).hex()}


def authenticate(record, kind, expected_key):
    fields(record, "body", "signature")
    key = Ed25519PublicKey.from_public_bytes(unhex(expected_key, 32))
    try:
        key.verify(unhex(record["signature"], 64), message(kind, record["body"]))
    except InvalidSignature as exc:
        raise ValueError(f"invalid {kind} signature") from exc
    return record["body"]
