#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public v2 model, schedule, signing, verifier and command line."""

from importlib.util import find_spec
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest.mock import patch

from network import cli, reject
from boros import Sequential, load, optim, submission, wide
from boros.classification import assess
from boros_run.records import decode_record, digest, encode

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
Y = [0, 1, 1, 0]


def roundtrip(tmp):
    for i, rule in enumerate((optim.SGD(.2), optim.SGD(.15, .6), optim.Adam(.02), optim.AdamW(.02))):
        m = Sequential(2, 80, 2, classifier=True, loss="cross_entropy", optimizer=rule)
        assert m.verify() and m.updates == 0
        path = tmp / f"{i}.bnet"
        head = m.fit(X, Y, epochs=25).save(path)
        resumed = load(path, expect=head)
        assert resumed.replay_required and resumed.optimizer == rule
        assert resumed.verify(X, Y)
        with patch("boros.wide.MAX_STEPS", 9):
            end = resumed.fit(X, Y, epochs=30)
            assert end.verify(X, Y, expanded=True)
        full = m.fit(X, Y, epochs=55)
        assert full == end and full.state_bytes == end.state_bytes
        assert end.save(tmp / f"end{i}") == full.save(tmp / f"full{i}")
        assert end.predict(X) == Y and end.diagnose(X, Y)["match"]
        assert assess(end, X, Y) == dict(rows=4, correct=4, accuracy=1.)
        assert end.evaluate(X, Y)["cross_entropy"] < .2
        assert all(abs(sum(row)-1) < 1e-14 for row in end.predict_proba(X))
        assert len(end.state_bytes) == len(end.parameters)*(rule.slots+1)
    print("SGD, momentum, Adam and AdamW matched uninterrupted training and replay exactly")


def chunking():
    x = [[float(i % 17)/17, float(i % 7)/7] for i in range(263)]
    y = [i % 3 for i in range(len(x))]
    m = Sequential(2, 17, 3, classifier=True, loss="cross_entropy", optimizer=optim.AdamW())
    settings = dict(epochs=3, batch_size=129, shuffle_seed=37)
    full = m.fit(x, y, **settings).fit(x, y, batch_size=65, lr=0.002)
    with patch("boros.wide.MAX_STEPS", 2), patch("boros.wide.MAX_INDEX", 180):
        split = m.fit(x, y, **settings).fit(x, y, batch_size=65, lr=0.002)
        assert split == full and full.verify(x, y)
    assert full.updates == 14
    # The replay order is regenerated without invoking the training shuffler.
    with patch("boros.runtime.permutation", return_value=bytes(2*len(x)*3)):
        altered = m.fit(x, y, **settings)
        assert full.verify(x, y)
    reject(lambda: altered.verify(x, y), "dense_verify rejected")
    reject(lambda: full.verify(x[::-1], y), "ordered training data")
    packed = memoryview(bytes([0, 0, 0, 255, 255, 0, 255, 255])).cast("B", (4, 2))
    m = Sequential(2, 80, 2, classifier=True, optimizer=optim.Adam(), scale=255)
    trained = m.fit(packed, Y)
    explicit = [[255*v for v in row] for row in X]
    assert trained.state_bytes == m.fit(explicit, Y).state_bytes
    assert trained.verify(packed, Y) and trained.scores(packed) == trained.scores(explicit)
    reject(lambda: trained.verify(explicit, Y), "ordered training data")
    print("Wide batches, partial batches, independently rebuilt orders and packed bytes passed")


def prepared(tmp):
    for m in (Sequential(2, 4, 2, classifier=True),
              Sequential(2, 80, 2, classifier=True, optimizer=optim.AdamW())):
        x = [row[:] for row in X]
        y = list(Y)
        data = m.prepare(x, y)
        assert len(data) == 4 and "rows=4" in repr(data)
        reject(lambda: setattr(data, "digest", "0"*64), errors=(AttributeError,))
        x[0][0] = y[0] = 1
        start = m.fit(data, epochs=3, batch_size=3)
        assert start == m.fit(X, Y, epochs=3, batch_size=3)
        assert start.evaluate(data) == start.evaluate(X, Y)
        assert start.verify(data, expanded=True) and start.diagnose(data)["match"]
        reject(lambda: start.fit(m.prepare(x, y)), "ordered training data")
        reject(lambda: start.verify(data, Y), "already includes")
        reject(lambda: start.fit(X), "features and targets")
        reject(lambda: Sequential(2, 2).fit(data), "formats differ")
        name = tmp / f"prepared-{m.widths[1]}"
        start.save(name)
        assert load(name).fit(data) == start.fit(X, Y)
    src = bytearray([0, 0, 0, 255, 255, 0, 255, 255])
    buf = memoryview(src).cast("B", (4, 2)).toreadonly()
    model = Sequential(2, 65, 2, classifier=True, scale=255, optimizer=optim.SGD(.1))
    data = model.prepare(buf, Y)
    baseline = model.fit(buf, Y, epochs=2)
    src[:] = bytes(8)
    assert data.packed and data.table and data.table[2] == 0
    assert model.fit(data, epochs=2) == baseline and baseline.verify(data)
    assert Sequential(2, 8, 2, classifier=True, scale=255, optimizer=optim.Adam()).fit(data).verify(data)
    reject(lambda: m.fit(data), "formats differ")
    reject(lambda: baseline.verify(buf, Y), "ordered training data")
    reject(lambda: model.prepare(buf, [1, True, 0, 0]), "class label")
    with patch("boros.wide.MAX_TABLE", 72):
        assert model.fit(data, epochs=2) == baseline
    with patch("boros.wide.MAX_TABLE", 54):
        assert model.fit(data, epochs=2, batch_size=3).verify(data, expanded=True)
    print("Prepared rows, mutation isolation, reuse, compatibility and expanded replay passed")


def parse(raw):
    magic, length = struct.unpack_from("<9sI", raw)
    assert magic == b"BOROSNET2"
    return decode_record(raw[13:13+length]), raw[13+length:]


def reframe(body, state, key=None):
    body["state_sha256"] = digest(state)
    if key is None:
        metadata = encode({"body": body, "sha256": digest(encode(body))})
    else:
        from boros_run.signing import sign
        metadata = encode(sign(key, "network", body))
    return struct.pack("<9sI", b"BOROSNET2", len(metadata)) + metadata + state


def flipped(state, index):
    altered = bytearray(state)
    altered[index] ^= 1
    return bytes(altered)


def tampering(tmp):
    path = tmp / "state"
    trained = Sequential(2, 3, 2, classifier=True, optimizer=optim.AdamW()).fit(X, Y, epochs=3)
    original = trained.save(path)
    raw = path.read_bytes()
    record, state = parse(raw)
    name = tmp / "changed"
    for pos in (0, 6*8, 12*8):
        changed = flipped(state, pos)
        name.write_bytes(reframe(record["body"], changed))
        reject(lambda: load(name, expect=original), "pinned head")
        altered = load(name)
        reject(lambda: altered.verify(X, Y), "dense_verify rejected")
        reject(lambda: altered.fit(X, Y), "dense_verify rejected")
        report = altered.diagnose(X, Y)
        assert report["changed_bits"] == 1 and report["expected_sha256"] == digest(state)
        assert report["changes"][0]["slot"] == ("value", "first_moment", "second_moment")[pos//48]
        if pos:
            assert altered.parameters == trained.parameters and altered.scores(X) == trained.scores(X)
    for data in (raw[:10], raw+b"x", raw[:-1], flipped(raw, len(raw)-1),
                 reframe(record["body"], state[:-1]),
                 reframe(record["body"], struct.pack("<d", float("nan"))+state[8:]),
                 reframe(record["body"], state[:96]+struct.pack("<d", -1)+state[104:])):
        name.write_bytes(data)
        reject(lambda: load(name))
    for updates in (True, -1, trained.updates+1):
        name.write_bytes(reframe(dict(record["body"], updates=updates), state))
        reject(lambda: load(name))
    for call in (lambda: optim.SGD(momentum=1), lambda: optim.Adam(betas=(.9, 1)),
                 lambda: optim.AdamW(eps=0), lambda: optim.AdamW(weight_decay=-1),
                 lambda: Sequential(2, 2, loss="cross_entropy"),
                 lambda: Sequential(2, 2, loss="other"),
                 lambda: Sequential(4096, 4096, optimizer=optim.Adam()),
                 lambda: Sequential(2, 2, optimizer="Adam"),
                 lambda: Sequential(1, 65).fit([[1]], [[0]*65], batch_size=4097)):
        reject(call)
    print("Rejected invalid states and localized independent value and moment edits")


def signed(tmp):
    from boros_run import signing
    owner = tmp / "owner"
    worker = tmp / "worker"
    signing.generate(owner)
    signing.generate(worker)
    model = Sequential(2, 80, 2, loss="cross_entropy", classifier=True, optimizer=optim.AdamW())
    start = model.fit(X, Y, epochs=3, batch_size=3)
    path = tmp / "start.bnet"
    directory = tmp / "candidate"
    head = start.save(path, sign_with=owner)
    settings = dict(epochs=4, lr=.002, owner=owner/"public.hex", expect=head, context=digest(b"round"))
    result = submission.submit(path, X, Y, out=directory, sign_with=worker, **settings)

    def verify():
        return submission.verify(path, X, Y, submission=directory, worker=worker/"public.hex", **settings)

    assert verify() == result
    candidate = directory / "candidate.bnet"
    receipt = directory / "submission.json"
    loaded = load(candidate, owner=worker/"public.hex", expect=result)
    assert loaded.state_bytes == start.fit(X, Y, epochs=4, lr=.002).state_bytes
    assert loaded.verify(X, Y)
    reject(lambda: loaded.save(tmp / "unsigned"), "sign_with")
    record, state = parse(candidate.read_bytes())
    key = signing.private_key(worker)
    receipt_body = decode_record(receipt.read_bytes())["body"]

    def forged(body, payload):
        data = reframe(body, payload, key)
        candidate.write_bytes(data)
        receipt.write_bytes(encode(signing.sign(key, "submission", dict(receipt_body, candidate=digest(data)))))

    forged(record["body"], flipped(state, 2*80*8))
    reject(verify, "dense_verify rejected")
    changed = dict(record["body"], optimizer=optim.describe(optim.AdamW(weight_decay=.05)))
    forged(changed, state)
    reject(verify, "model settings")
    print("Signed parent and continuation accepted, re-signed moment and optimizer changes rejected")


def command_line(tmp):
    data, inputs = tmp / "train.csv", tmp / "test.csv"
    data.write_text("0,0,0\n0,1,1\n1,0,1\n1,1,0\n")
    inputs.write_text("0,0\n0,1\n1,0\n1,1\n")
    first, last = tmp/"first.bnet", tmp/"last.bnet"
    pin = cli("train", data, "--classes", "2", "--hidden", "80", "--optimizer", "adamw",
              "--loss", "cross_entropy", "--lr", ".02", "--batch-size", "128",
              "--epochs", "25", "--out", first)
    cli("resume", first, data, "--expect", pin, "--out", last, "--epochs", "30")
    assert json.loads(cli("inspect", last))["format"] == "BOROSNET2"
    assert "55 epochs" in cli("verify", last, data, "--expanded")
    assert cli("predict", last, inputs).splitlines() == list(map(str, Y))
    for row in cli("predict", last, inputs, "--probabilities").splitlines():
        assert abs(sum(map(float, row.split(",")))-1) < 1e-14
    assert json.loads(cli("assess", last, data))["correct"] == 4
    cli("train", data, "--classes", "2", "--optimizer", "adam", "--momentum", ".5",
        "--out", tmp/"bad", error="applies to SGD")
    print("CLI wide train, resume, inspect, expanded verification, predictions and labels passed")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        roundtrip(tmp)
        chunking()
        prepared(tmp)
        tampering(tmp)
        if find_spec("cryptography"):
            signed(tmp)
        command_line(tmp)
