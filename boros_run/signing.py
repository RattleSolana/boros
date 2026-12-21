# SPDX-License-Identifier: Apache-2.0
"""Sign and authenticate domain-separated Boros records with Ed25519."""

import os
from pathlib import Path
import stat

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from ._resources import read
from .records import encode, fields, require, unhex, unique_write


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
    try:
        key = serialization.load_pem_private_key(read(path, 4096), password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
        raise ValueError("expected a readable Ed25519 signing key") from exc
    require(isinstance(key, Ed25519PrivateKey), "expected an Ed25519 signing key")
    require(key_id(key) == public_id(path.with_name("public.hex")), "key pair mismatch")
    return key


def public_id(file):
    text = read(file, 128).decode("ascii").strip()
    unhex(text, 32)
    return text


def message(kind, body):
    if kind in ("graph-checkpoint", "graph-run"):
        prefix = b"Boros/Graph/v1\0"
    elif kind in ("network", "submission"):
        prefix = b"Boros/Dense/v1\0"
    else:
        prefix = b"Boros/Linear/v1\0"
    return prefix + kind.encode("ascii") + b"\0" + encode(body)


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
