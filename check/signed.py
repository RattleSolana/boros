#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise LIN1 or legacy CSV workers and replay with temporary local keys."""

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boros_run.execution import Verifier, Worker, train
from boros_run.protocol import Assignment, History
from boros_run.records import decode_record, digest, encode, load_record
from boros_run.signing import authenticate, key_id, private_key, sign
from verify.packet import Batch, zeros


def cli(*args, error=None):
    result = subprocess.run([sys.executable, "-B", "-m", "boros_run", *args], cwd=ROOT,
                            stdin=subprocess.DEVNULL, text=True, capture_output=True, timeout=30)
    if error is None and result.returncode == 0 and not result.stderr:
        return result.stdout.strip()
    if error and result.returncode == 2 and error in result.stderr and not result.stdout:
        return
    raise AssertionError(f"{args[0]} returned {result.returncode}, {result.stderr[:300]}")


def reject(reason, operation, *args):
    try:
        operation(*args)
    except ValueError as exc:
        if reason not in str(exc):
            raise AssertionError(f"expected {reason!r}, got {exc!r}") from exc
        return
    raise AssertionError(f"missed rejection for {reason!r}")


def run(folder, worker, binary):
    verifier = Verifier(binary)
    owner, left, right, other = [folder / n for n in ("owner", "left", "right", "other")]
    identities = [cli("keygen", folder) for folder in (owner, left, right, other)]
    keys = [private_key(p) for p in (owner, left, right, other)]
    public = [p / "public.hex" for p in (owner, left, right, other)]
    if identities != [key_id(k) for k in keys] or len(set(identities)) != 4:
        raise AssertionError("public keys disagree")
    secret = other / "signing.boros.key"
    secret.chmod(0o640)
    reject("owner-only", private_key, other)
    secret.chmod(0o600)
    cli("keygen", owner, error="File exists")
    data = folder / "training.csv"
    data.write_bytes(b"1,3,-2,5\n-1,-1,0,-1\n")
    batch = Batch.from_csv(data, 3)
    common = ["--data", data, "--verifier", binary]
    options = ["--owner", public[0], *common]
    assign = ["assign", "--key", owner, "--outputs", "3", "--rate", "0.125", *common]
    command = ["--linear-fit", worker.path] if isinstance(worker, Worker) else ["--worker", worker]
    work = ["work", *command, *options]
    first = folder / "one.bplan"
    a, b = folder / "a.breply", folder / "b.breply"
    state = folder / "one.brun"
    plan = ["--plan", first]
    cli(*assign, "--steps", "4", "--workers", public[1], public[1],
        "--out", first, error="duplicate worker")
    cli(*assign, "--steps", "4", "--workers", public[1], public[2], "--out", first)
    cli(*work, *plan, "--key", other, "--out", a, error="no assignment")
    cli(*work, *plan, "--key", left, "--out", a)
    cli(*work, *plan, "--key", right, "--out", b)
    cli("check", *options, *plan, "--reply", a)
    combine = ["combine", *options, *plan, "--out", state, "--replies"]
    cli(*combine, a, error="one result per worker")
    cli(*combine, a, a, error="duplicate result")
    assignment = Assignment.open(load_record(first), identities[0], data)
    replies = [load_record(p) for p in (a, b)]
    if isinstance(worker, Worker):
        for reply in replies:
            if reply["body"]["build"] != worker.expected:
                raise AssertionError("wrong worker identity")
        changed_worker = folder / "incorrect.worker"
        changed_worker.write_bytes(b"not a worker")
        reject("worker differs", Worker, changed_worker)
    body = deepcopy(replies[1]["body"])
    changed = bytearray.fromhex(body["result"])
    changed[-8] ^= 1
    body["result"] = changed.hex()
    incorrect = sign(keys[2], "result", body)
    authenticate(incorrect, "result", identities[2])
    wrong = folder / "wrong.breply"
    wrong.write_bytes(encode(incorrect))
    cli(*combine, a, wrong, error="Rattle replay rejected")
    if state.exists():
        raise AssertionError("failed merge saved a partial history")
    print("Rejected a correctly signed one-bit worker error before writing a checkpoint.")

    # A failure must also be visible if the host slices correctly but merges incorrectly.
    from unittest.mock import patch
    with patch("boros_run.protocol.join", return_value=zeros(1, 3)):
        h = History(identities[0], batch)
        reject("Rattle replay rejected", h.combine, assignment, replies, verifier)
        if h.head is not None or h.completed or h.rounds:
            raise AssertionError("rejected join changed the prior state")

    old_head = cli(*combine, b, a)
    cli(*combine, a, b, error="File exists")
    check = History(identities[0], batch)
    check.combine(assignment, replies, verifier)
    if old_head != check.head or check.bytes() != state.read_bytes():
        raise AssertionError("arrival order changed the result")
    if check.output != b"BOROSLN1\x01\x03" + struct.pack("<6d", 1.875, -.9375, 2.8125,
                                                        .9375, -.9375, 1.875):
        raise AssertionError("incorrect four-step parameters")

    # Exchange only ordinary files with a fresh directory. No worker executable
    # or private key is needed to verify a checkpoint.
    receiver = folder / "receiver"
    receiver.mkdir()
    for path in (state, public[0], data, binary):
        shutil.copy2(path, receiver / path.name)
    prior = receiver / state.name
    params = receiver / "model.bin"
    verify = ["verify", "--data", receiver / data.name, "--verifier", receiver / binary.name,
              "--owner", receiver / "public.hex"]
    cli(*verify, "--checkpoint", prior, "--expect", old_head, "--export", params)
    if params.read_bytes() != check.output:
        raise AssertionError("receiver exported incorrect parameters")
    (receiver / data.name).write_bytes(b" 1.0,3,-2,5\r\n-1,-1,0,-1\r\n")
    cli(*verify, "--checkpoint", prior, "--expect", old_head)
    previous = ["--previous", prior, "--expect", old_head]
    second = folder / "two.bplan"
    # Rotate workers and give all output columns to one new identity.
    cli(*assign, "--steps", "1", "--workers", public[3], "--out", second,
        "--previous", prior, error="both --previous")
    cli(*assign, "--steps", "1", "--workers", public[3], "--out", second, *previous)
    next_plan = ["--plan", second]
    reply = folder / "next.breply"
    cli(*work, *next_plan, "--key", other, "--out", reply, error="wrong prior")
    cli(*work, *next_plan, "--key", other, "--out", reply, *previous)
    final = folder / "two.brun"
    head = cli("combine", *options, *next_plan, *previous, "--out", final, "--replies", reply)
    cli(*verify, "--checkpoint", prior, "--expect", head, error="pinned head")
    cli(*verify, "--checkpoint", final, "--expect", head)
    five = History.replay(final, head, identities[0], data, verifier)
    whole, _ = train(worker, batch, zeros(1, 3), 5, .125)
    if five.output != whole or five.completed != 5 or len(five.rounds) != 2:
        raise AssertionError("uninterrupted fit differs")
    print("Two workers, reversed arrivals, independent replay, key rotation and 4 + 1 resume passed.")

    reject("invalid assignment signature", Assignment.open, assignment.record, identities[1], batch)
    alternate = History(identities[0], batch).assign(keys[0], identities[1:3], .234375, 1)
    reject("another assignment", alternate.check_result, replies[0], verifier)
    for field, bad, error in (
        ("slot", False, "expected integer"), ("slot", 2, "expected integer"),
        ("build", "z", "encoded bytes"), ("result", "00", "encoded bytes"),
    ):
        signed = sign(keys[1], "result", dict(replies[0]["body"], **{field: bad}))
        reject(error, assignment.check_result, signed, verifier)
    for field, bad, error in (
        ("round", False, "expected integer"), ("steps", 256, "expected integer"),
        ("steps", 0, "expected integer"), ("rate", "000000000000f87f", "invalid rate"),
        ("outputs", 64, "batch differs"), ("initial", whole.hex(), "zero initial model"),
        ("workers", identities, "distinct workers"), ("owner", identities[1], "wrong plan"),
    ):
        signed = sign(keys[0], "assignment", dict(assignment.spec, **{field: bad}))
        reject(error, Assignment.open, signed, identities[0], batch)
    modified = deepcopy(replies[0])
    modified["body"]["slot"] = 1
    reject("invalid result signature", assignment.check_result, modified, verifier)
    foreign = sign(keys[2], "result", replies[0]["body"])
    reject("invalid result signature", assignment.check_result, foreign, verifier)
    for key in keys:
        if key.private_bytes_raw().hex().encode() in final.read_bytes():
            raise AssertionError("private material in checkpoint")
    for raw in [b'{"a":1,"a":1}\n', b'{}\n{}\n', b'{"a":NaN}\n', b' [1]\n',
                b'[0.0]\n', b'{"a":' + b'[' * 1200 + b']' * 1200 + b'}\n']:
        reject("", decode_record, raw)

    def bad_history(record, reason):
        path = folder / "edited.brun"
        raw = encode(record)
        path.write_bytes(raw)
        reject(reason, History.replay, path, digest(raw), identities[0], data, verifier)

    two = load_record(final)
    bad_history(dict(two, rounds=two["rounds"][1:]), "wrong prior")
    bad_history(dict(two, rounds=two["rounds"][::-1]), "wrong prior")
    bad_history(dict(two, rounds=two["rounds"][:1]*2), "wrong prior")
    second_spec = two["rounds"][1]["plan"]["body"]
    for mutation in ({"parent": "00"*32}, {"run": "00"*16}, {"completed": 3},
                     {"initial": zeros(1, 3).hex()}):
        altered = deepcopy(two)
        altered["rounds"][1]["plan"] = sign(keys[0], "assignment", second_spec | mutation)
        bad_history(altered, "wrong prior")
    one = load_record(state)
    one["rounds"][0]["replies"].reverse()
    bad_history(one, "canonical worker order")
    two["rounds"][0]["plan"]["body"]["steps"] = 3
    bad_history(two, "invalid assignment signature")
    data.write_bytes(b"1,3,-2,5\n-1,-1,-0,-1\n")
    reject("batch differs", History.replay, final, head, identities[0], data, verifier)
    fake = receiver / binary.name
    sidecar = fake.with_name(fake.name + ".verdict")
    sidecar.write_bytes(b"different")
    reject("verdict bytes", Verifier, fake)
    sidecar.unlink()
    fake.chmod(0o700)
    fake.write_bytes(b"unexpected executable")
    reject("pinned verdict", Verifier, fake)
    print("Signer, assignment, numerical, byte format, chain, rollback and verifier controls passed.")


def dimensions(worker, binary):
    verifier = Verifier(binary)
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    owner = Ed25519PrivateKey.generate()
    for m, k, n, count, steps in [(1, 1, 1, 1, 255), (7, 13, 17, 4, 3), (64, 64, 64, 5, 2)]:
        def values(total):
            return struct.pack(f"<{total}d", *[((i*7) % 11 - 6) / 31 for i in range(total)])
        batch = Batch(m, k, n, values(m*k), values(m*n))
        keys = [Ed25519PrivateKey.generate() for _ in range(count)]
        h = History(key_id(owner), batch)
        job = h.assign(owner, list(map(key_id, keys)), .001, steps)
        h.combine(job, [job.work(key, worker) for key in reversed(keys)], verifier)
        if h.output != train(worker, batch, zeros(k, n), steps, .001)[0]:
            raise AssertionError("partition disagrees with whole model")
    print("Single-output, uneven 17-column and full 64 × 64 × 64 replay passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("verifier", type=Path)
    parser.add_argument("--checked", action="store_true", help="use a pinned LIN1 worker")
    args = parser.parse_args()
    worker = Worker(args.worker) if args.checked else args.worker.resolve()
    with TemporaryDirectory(prefix="boros-signed-test-") as tmp:
        run(Path(tmp), worker, args.verifier.resolve())
    dimensions(worker, args.verifier.resolve())
