#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the public host interface against real proof-enabled executables."""

import argparse
from dataclasses import FrozenInstanceError
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boros import Sequential, load, runtime
from boros.classification import assess, classify
from boros.__main__ import describe
from boros.data import csv_training
from boros.runtime import executable
from boros_run.records import decode_record, digest, encode, require
from verify.packet import zeros

X, Y = [[1], [-1]], [[3], [-1]]
XOR = [[0, 0], [0, 1], [1, 0], [1, 1]]
LABELS = [0, 1, 1, 0]


def reject(call, reason="", errors=(ValueError,)):
    try:
        call()
    except errors as exc:
        require(reason in str(exc), f"unexpected failure: {exc}")
        return
    raise AssertionError(f"expected rejection ({reason})")


def cli(*args, error=None, status=0):
    run = subprocess.run([sys.executable, "-B", "-m", "boros", *args], cwd=ROOT,
                         text=True, capture_output=True, timeout=300)
    if error is not None:
        require(run.returncode == 2 and error in run.stderr and not run.stdout
                and "Traceback" not in run.stderr, run.stderr)
    else:
        require(run.returncode == status, run.stderr)
    return run.stdout.strip()


def models(tmp):
    m = Sequential(1, 1, seed=0)
    require(m.parameters == zeros(1, 1) and m.verify(), "wrong initial model")
    initial = tmp / "initial.bnet"
    m.save(initial)
    require(load(initial).verify() and "0 updates" in cli("verify", initial), "initialization")
    reject(lambda: m.verify(X, Y), "no training data")
    opts = dict(lr=0.25, shuffle_seed=None, batch_size=2)
    first = m.fit(X, Y, **opts)
    require(m.epochs == 0 and first.epochs == first.updates == 1, "input changed")
    require(first.fit(X, Y).predict([[2]]) == [[3.75]], "options lost on continuation")
    info = describe(first)
    info["schedule"][0]["epochs"] = 9
    info["widths"][0] = 5
    require(first.epochs == 1 and first.widths == (1, 1), "metadata leaked")
    reject(lambda: setattr(first.schedule[0], "lr", 0), errors=(FrozenInstanceError,))
    fourth = first.fit(X, Y, epochs=3)
    require(fourth.predict(X) == [[2.8125], [-0.9375]], "incorrect Linear predictions")
    require(fourth.verify(X, Y), "replay failed")
    saved = tmp / "four.bnet"
    head = fourth.save(saved)
    reject(lambda: fourth.save(saved), errors=(FileExistsError,))
    reject(lambda: load(saved, expect="00" * 32), "pinned head")
    data = tmp / "expanded.csv"
    data.write_text("1,3\n-1,-1\n")
    require("4 updates" in cli("verify", saved, data, "--expanded"), "missing expanded CLI replay")
    restored = load(saved, expect=head)
    require(restored.diagnose(X, Y)["match"], "unexpected differences on disk")
    require(restored.replay_required, "diagnosis accepted a loaded training history")
    reject(lambda: restored.diagnose(X, Y, limit=-1), "limit")
    reject(lambda: m.diagnose(X, Y), "untrained")
    reject(lambda: restored.verify(), "original training data")
    reject(lambda: restored.fit(X[::-1], Y[::-1]), "ordered training data")
    reject(lambda: restored.verify(X, [[4], [-1]]), "ordered training data")
    resume = restored.fit(X, Y)
    require(resume == m.fit(X, Y, epochs=5, **opts), "resume differed from continuous training")
    require(resume.predict([[2]]) == [[4.84375]] and resume.verify(X, Y), "wrong forecast")
    require(restored.verify(X, Y) and not restored.replay_required, "unchanged replay state")
    require(restored.save(tmp / "copy.bnet") == head, "changed checkpoint on reload")

    xor = Sequential(2, 8, 2, classifier=True)
    result = xor.fit(XOR, LABELS, lr=0.1, epochs=200)
    require(result.verify(XOR, LABELS) and result.predict(XOR) == LABELS, "nonlinear prediction")
    metrics = result.evaluate(XOR, LABELS)
    require(metrics["accuracy"] == 1 and metrics["mse"] < 0.000064, "unexpected XOR error")
    require(xor.predict([[0, 0]]) == [0], "ties must select the first class")
    require(result.predict(XOR * 33) == LABELS * 33, "prediction boundary")
    require(classify(result, XOR * 33) == LABELS * 33, "checked class order or tail")
    require(assess(result, XOR * 33, LABELS * 33) == {"rows": 132, "correct": 132, "accuracy": 1.0},
            "incorrect checked count")
    require(assess(result, XOR, [0, 0, 1, 0])["correct"] == 3, "off-by-one count")
    reject(lambda: assess(m, X, [0, 1]), "classifier")
    reject(lambda: assess(result, XOR, [0, 2, 1, 0]), "class label")
    reject(lambda: assess(result, XOR, [0, .5, 1, 0]), "integer")
    reject(lambda: assess(result, XOR, LABELS[1:]), "one reference")
    reject(lambda: assess(result, XOR, LABELS * 2), "too many reference")
    multi = Sequential(1, 2, seed=0).fit(X, [[3, -2], [-1, 0]], lr=.25, epochs=4)
    require(multi.predict(X) == [[2.8125, -1.875], [-0.9375, 0.0]], "multiple outputs")
    print("Linear, multi-output regression, XOR, initialization, saved state and continuation passed")


def chunks(tmp):
    x, y = XOR * 16 + [[1, 0]], LABELS * 16 + [1]
    m = Sequential(2, 4, 3, 2, classifier=True, scale=2)
    a = m.fit(x, y, epochs=3, lr=.02, batch_size=7, shuffle_seed=5)
    continuous = a.fit(x, y, epochs=2, lr=.01, batch_size=64, shuffle_seed=None)
    calls = []
    invoke = runtime.invoke

    def inspect(binary, request):
        calls.append((binary.name, request[:4]))
        return invoke(binary, request)

    with (patch("boros.runtime.invoke", side_effect=inspect),
          patch("boros.data.Dataset.indexed", side_effect=AssertionError("training packet reused")),
          patch("boros.runtime.permutation", side_effect=AssertionError("training shuffle reused"))):
        require(continuous.verify(x, y), "multi-phase indexed replay failed")
        require(calls == [("indexed_verify_net", b"IVR1")], "unexpected indexed replay calls")
        calls.clear()
        require(continuous.verify(x, y, expanded=True), "expanded replay failed")
        require(calls == [("verify_net", b"SEQ1")], "explicit replay used a different verifier")
        reject(lambda: continuous.verify(x, y, expanded="False"), "boolean")

    # Independently computed host order must expose a wrong but legal PRM1 shuffle.
    def reverse(rows, epochs, seed):
        return struct.pack(f"<{rows}H", *reversed(range(rows))) * epochs

    with patch("boros.runtime.permutation", side_effect=reverse):
        wrong = m.fit(x, y, epochs=3, lr=.02, batch_size=7, shuffle_seed=5)
    require(wrong.parameters != a.parameters, "order control has no effect")
    reject(lambda: wrong.verify(x, y), "indexed_verify_net rejected")
    reject(lambda: wrong.verify(x, y, expanded=True), "verify_net rejected")
    # Force expanded FIT1 frames through multiple chunks and compare with IDX1.
    with (patch("boros.data.Dataset.prefer_indexed", return_value=False),
          patch("boros.data.CHUNK_UPDATES", 3), patch("boros.data.CHUNK_BYTES", 2100)):
        split = m.fit(x, y, epochs=2, lr=.02, batch_size=7, shuffle_seed=5)
        p = tmp / "split.bnet"
        split.save(p)
        b = load(p).fit(x, y).fit(x, y, epochs=2, lr=.01, batch_size=64, shuffle_seed=None)
        require(b == continuous and b.epochs == 5 and b.updates == 34 and len(b.schedule) == 2,
                "chunk boundaries changed the model")
        require(b.verify(x, y), "chunked verification failed")
        require(b.diagnose(x, y)["match"], "chunked difference mask failed")
        require(b.save(tmp / "joined.bnet") == continuous.save(tmp / "continuous.bnet"),
                "checkpoint encoding depends on chunk boundaries")
    print("Shuffled, short and multi-phase batches agree across chunk boundaries")


def invalid(tmp):
    m = Sequential(1, 1, seed=0)
    for call in (
        lambda: Sequential(1), lambda: Sequential(*(1,) * 66), lambda: Sequential(4097, 1),
        lambda: Sequential(2, 3, 2, seed=0), lambda: Sequential(False, 1),
        lambda: Sequential(1, 1, classifier=True), lambda: Sequential(1, 1, scale=0),
        lambda: m.predict([]), lambda: m.predict([1]), lambda: m.predict([[float("inf")]]),
        lambda: m.fit(X, Y[:1]), lambda: m.fit(X, Y, epochs=-1), lambda: m.fit(X, Y, lr=-.1),
        lambda: m.fit(X, Y, batch_size=65), lambda: m.fit(X, Y, shuffle_seed=0),
        lambda: m.fit(X, Y, lr=float("nan")), lambda: m.fit(X, Y, epochs=2**21),
        lambda: m.fit(X, Y, lr=2.0**499),
        lambda: Sequential(1, 2, classifier=True).fit(X, [0, .5]),
    ):
        reject(call)
    p = tmp / "four.bnet"
    raw = p.read_bytes()
    bad = tmp / "bad.bnet"
    for sample in (raw[:-1], raw + raw, b"{}", b"[[]]\n", b'{"body":0,"body":0}\n',
                   b'{"body":Infinity}\n', b"[" * 1500 + b"]" * 1500):
        bad.write_bytes(sample)
        reject(lambda: load(bad))
    for name, value in (("widths", [1, 2]), ("scale", "00" * 8), ("rows", True),
                        ("phases", [{}]), ("data", "aa"), ("seed", -1)):
        record = decode_record(raw)
        record["body"][name] = value
        record["sha256"] = digest(encode(record["body"]))
        bad.write_bytes(encode(record))
        reject(lambda: load(bad))
    record = decode_record(raw)
    changed = bytearray.fromhex(record["body"]["parameters"])
    changed[-8] ^= 1
    record["body"]["parameters"] = changed.hex()
    bad.write_bytes(encode(record))
    reject(lambda: load(bad), "checksum")
    record["sha256"] = digest(encode(record["body"]))
    bad.write_bytes(encode(record))
    altered = load(bad)
    report = altered.diagnose(X, Y)
    item, = report["changes"]
    require(not report["match"] and report["changed_bits"] == report["changed_bytes"] == 1
            and item["bits_in_value"] == [0] and item["byte_offset"] == 18
            and item["layer"] == 1 and item["field"] == "bias" and item["output"] == 0
            and report["expected_sha256"] == digest(load(p).parameters),
            "wrong one-bit location or replay digest")
    limited = altered.diagnose(X, Y, limit=0)
    require(limited["omitted_bytes"] == 1 and not limited["changes"], "report truncation")
    result = cli("diagnose", bad, ROOT / "examples/csv/train.csv", status=1)
    require(json.loads(result) == report, "diagnose CLI disagrees with API")
    require(altered.replay_required, "a mismatch must never count as verification")
    reject(lambda: altered.verify(X, Y), "verify_net rejected")
    reject(lambda: altered.fit(X, Y), "verify_net rejected")
    reject(lambda: altered.save(tmp / "never.bnet", sign_with=tmp), "replay a loaded model")
    path = tmp / "train_net"
    shutil.copyfile(executable("train_net"), path)
    path.chmod(0o700)
    with patch.dict(os.environ, BOROS_BIN_DIR=str(tmp)):
        path.with_suffix(".verdict").write_bytes(b"wrong")
        reject(lambda: m.fit(X, Y), "verdict differs")
        path.with_suffix(".verdict").unlink()
        axioms = path.with_suffix(".verdict.axioms")
        axioms.touch()
        reject(lambda: m.fit(X, Y), "axiom list")
        axioms.unlink()
        path.write_bytes(b"wrong")
        reject(lambda: m.fit(X, Y), "pinned verdict")
    print("Malformed records, numeric limits, altered parameters and changed runtime rejected")


def commands(tmp):
    x, query = ROOT / "examples/csv/train.csv", ROOT / "examples/csv/predict.csv"
    a, b = tmp / "cli.bnet", tmp / "more.bnet"
    from boros_run._programs import TARGETS
    require(cli("doctor").splitlines() == [f"{name} matches the pinned verdict" for name in TARGETS],
            "missing programs")
    head = cli("train", x, "--seed", "0", "--outputs", "1", "--lr", ".25", "--no-shuffle",
               "--batch-size", "2", "--epochs", "4", "--out", a)
    require(head == digest(a.read_bytes()), "wrong CLI head")
    require(json.loads(cli("diagnose", a, x))["match"], "CLI diagnosis")
    require(json.loads(cli("inspect", a))["replay_required"], "wrong CLI replay indicator")
    require("4 updates" in cli("verify", a, x, "--expect", head), "wrong CLI update count")
    require(cli("predict", a, query).splitlines() == ["2.8125", "-0.9375"], "CLI prediction")
    require(json.loads(cli("evaluate", a, x))["sse"] == .0390625, "CLI SSE")
    cli("resume", a, x, "--out", b)
    require(load(b) == load(a).fit(X, Y), "resume paths diverged")
    cli("train", x, "--outputs", "1", "--out", a, error="File exists")
    cli("verify", a, error="original training data")
    cli("predict", a, x, error="expected 1")
    cli("resume", a, x, "--epochs", "0", "--out", tmp / "never.bnet", error="epochs")
    require(not (tmp / "never.bnet").exists(), "failed operation created output")
    cli("assess", a, x, error="classifier")
    data = tmp / "xor.csv"
    data.write_text("0,0,0\n0,1,1\n1,0,1\n1,1,0\n")
    query = tmp / "xor-inputs.csv"
    query.write_text("0,0\n0,1\n1,0\n1,1\n")
    out = tmp / "xor.bnet"
    cli("train", data, "--classes", "2", "--hidden", "8", "--epochs", "200",
        "--lr", ".1", "--out", out)
    require(json.loads(cli("assess", out, data))["correct"] == 4, "checked CLI assessment")
    require(cli("predict", out, query).splitlines() == list(map(str, LABELS)), "checked CLI labels")
    print("CLI train, resume, inspect, verify, diagnose, assess, evaluate and predict passed")


def signed(tmp):
    from boros_run import signing
    alice, bob = tmp / "owner", tmp / "other"
    signing.generate(alice)
    signing.generate(bob)
    pub = alice / "public.hex"
    seed = Sequential(1, 1, seed=0)
    path = tmp / "signed.bnet"
    head = seed.fit(X, Y, lr=.25).save(path, sign_with=alice)
    reject(lambda: load(path), "trusted owner")
    reject(lambda: load(path, owner=pub), "pinned head")
    reject(lambda: load(path, owner=bob / "public.hex", expect=head))
    signed_model = load(path, owner=pub, expect=head)
    reject(lambda: signed_model.save(tmp / "downgrade.bnet"), "sign_with")
    reject(lambda: signed_model.save(tmp / "early.bnet", sign_with=alice), "replay")
    more = signed_model.fit(X, Y)
    reject(lambda: more.save(tmp / "downgrade.bnet"), "sign_with")
    new = tmp / "signed-2.bnet"
    second = more.save(new, sign_with=alice)
    uninterrupted = seed.fit(X, Y, epochs=2, lr=.25)
    require(second == uninterrupted.save(tmp / "direct.bnet", sign_with=alice), "signed resume")
    reject(lambda: load(path, owner=pub, expect=second), "pinned head")
    require(load(new, owner=pub, expect=second).verify(X, Y), "signature and replay")
    initial = tmp / "signed-initial.bnet"
    origin = seed.save(initial, sign_with=alice)
    require(load(initial, owner=pub, expect=origin).verify(), "signed initialization")
    args = (path, ROOT / "examples/csv/train.csv", "--owner", pub, "--expect", head)
    cli("resume", *args, "--out", tmp / "unsafe.bnet", error="--sign-with")
    via_cli = tmp / "via-cli.bnet"
    require(second == cli("resume", *args, "--out", via_cli, "--sign-with", alice),
            "signed CLI resume")
    record = decode_record(path.read_bytes())
    body = record["body"]
    raw = bytearray.fromhex(body["parameters"])
    raw[-8] ^= 1
    body["parameters"] = raw.hex()
    # A real key holder can make an incorrect claim. Replay must still fail.
    wrong = encode(signing.sign(signing.private_key(alice), "network", body))
    false = tmp / "signed-wrong.bnet"
    false.write_bytes(wrong)
    loaded = load(false, owner=pub, expect=digest(wrong))
    claim = loaded.diagnose(X, Y)
    require(claim["changed_bits"] == 1 and loaded.replay_required, "signed one-bit diagnosis")
    result = cli("diagnose", false, args[1], "--owner", pub, "--expect", digest(wrong), status=1)
    require(json.loads(result) == claim, "signed diagnosis disagreement")
    reject(lambda: loaded.verify(X, Y), "verify_net rejected")
    reject(lambda: loaded.fit(X, Y), "verify_net rejected")
    print("Signed handoff, stale head, owner, signature and signed one-bit error passed")


def digits(tmp, demo):
    x, y = csv_training(demo / "train.csv", 10, True)
    test, labels = csv_training(demo / "test.csv", 10, True)
    initial = Sequential(64, 64, 10, scale=16, classifier=True)
    full = initial.fit(x, y, epochs=120, lr=.0625)
    saved = tmp / "forty.bnet"
    initial.fit(x, y, epochs=40, lr=.0625).save(saved)
    resumed = load(saved).fit(x, y, epochs=80)
    require(resumed == full and resumed.updates == 7200, "Optdigits resume")
    require(resumed.parameters == (demo / "digits.bin").read_bytes()[12:], "digit parameters")
    require(resumed.verify(x, y), "digit replay")
    metrics = resumed.evaluate(test, labels)
    require(metrics["correct"] == 1732 and metrics["rows"] == 1797, "wrong predictions")
    raw = b"".join(struct.pack("<10d", *s) for s in resumed.scores(test))
    require(digest(raw) == "c224a36ebe0ba1d4b8edf7fda58ba117f012a7b56939909e804e1fcff0fd7337",
            "nonidentical raw test scores")
    print("Matched 7,200 updates, all 38,500 parameter bytes and all 17,970 scores")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digits", type=Path, help="the reference demo's output directory")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="boros-host-") as work:
        tmp = Path(work)
        models(tmp)
        chunks(tmp)
        invalid(tmp)
        commands(tmp)
        if find_spec("cryptography"):
            signed(tmp)
        else:
            print("Install boros_run/requirements.txt for signed tests")
        if args.digits:
            digits(tmp, args.digits)


if __name__ == "__main__":
    main()
