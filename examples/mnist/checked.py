# SPDX-License-Identifier: Apache-2.0
"""Reproduce the fixed MNIST training and optimizer-state replay experiment."""

import json
from pathlib import Path
import struct

from boros import Sequential, load, optim, runtime
from boros.classification import assess
from boros.datasets import MNIST, mnist
from boros_run.records import decode_record, digest, encode, require, unique_write


def model():
    return Sequential(784, 128, 10, seed=12345, scale=255, classifier=True, loss="cross_entropy",
                      optimizer=optim.SGD(lr=.05, momentum=.9))


def _edited(path, destination):
    """Change one velocity bit and recompute both unsigned checksums."""
    raw = path.read_bytes()
    magic, length = struct.unpack_from("<9sI", raw)
    require(magic == b"BOROSNET2", "expected a binary checkpoint")
    body = decode_record(raw[13:13+length])["body"]
    state = bytearray(raw[13+length:])
    state[-8] ^= 1
    body["state_sha256"] = digest(state)
    meta = encode({"body": body, "sha256": digest(encode(body))})
    unique_write(destination, struct.pack("<9sI", magic, len(meta)) + meta + state)
    return load(destination)


def _negative(path, trained, training, test, score_digest):
    other = _edited(path, path.with_name("deliberately-wrong.bnet"))
    require(other.parameters == trained.parameters, "edit changed inference parameters")
    require(_scores(other, test[0]) == score_digest, "velocity changed a score")
    try:
        other.verify(*training)
    except ValueError as exc:
        if "dense_verify rejected" not in str(exc):
            raise
    else:
        raise AssertionError("replay accepted an incorrect velocity")
    report = other.diagnose(*training)
    require(report["changed_bits"] == 1 and report["expected_sha256"] == digest(trained.state_bytes),
            "wrong delta")
    item = report["changes"][0]
    require(item["layer"] == 2 and item["field"] == "bias" and item["slot"] == "velocity"
            and item["output"] == 9 and item["bits_in_value"] == [0], "wrong bit location")
    return report


def _scores(trained, features):
    return digest(b"".join(struct.pack("<10d", *row) for row in trained.scores(features)))


def reproduce(out, data, download=False):
    out = Path(out)
    require(not out.exists() and not out.is_symlink(), "choose a new output directory")
    programs = {name: digest(runtime.executable(name).read_bytes()) for name in
                ("dense_net", "dense_predict", "dense_verify", "dense_diff", "permutation")}
    training = mnist(data, download=download)
    out.mkdir(parents=True)
    initial = model()
    print("Training on all 60,000 training images", flush=True)
    first = initial.fit(*training, batch_size=128, epochs=4, shuffle_seed=1709)
    prefix = first.save(out/"first.bnet")
    print("Replaying the first four epochs before resuming", flush=True)
    resumed = load(out/"first.bnet", expect=prefix).fit(*training, epochs=8)
    head = resumed.save(out/"trained.bnet")
    print("Checking against an uninterrupted twelve-epoch run", flush=True)
    continuous = initial.fit(*training, batch_size=128, epochs=12, shuffle_seed=1709)
    require(resumed.state_bytes == continuous.state_bytes and continuous == resumed,
            "resumed model differs from uninterrupted training")
    final = load(out/"trained.bnet", expect=head)
    require(final.verify(*training), "replay failed")
    print(f"Matched {len(final.state_bytes):,} bytes after {final.updates:,} updates", flush=True)
    test = mnist(data, train=False, download=download)
    result = assess(final, *test)
    print(f"Test accuracy {result['correct']:,} / {result['rows']:,} ({result['accuracy']:.2%})",
          flush=True)
    score_digest = _scores(final, test[0])
    report = _negative(out/"trained.bnet", final, training, test, score_digest)
    print("All 100,000 scores matched byte for byte. Replay located a one-bit velocity change.", flush=True)
    evidence = {
        "dataset": "MNIST", "archives": MNIST, "widths": list(initial.widths),
        "seed": initial.seed, "scale": int(initial.scale), "loss": initial.loss,
        "optimizer": "SGD", "lr": "0.05", "momentum": "0.9", "batch_size": 128,
        "shuffle_seed": 1709, "split_epoch": 4, "epochs": final.epochs, "updates": final.updates,
        "training_rows": len(training[0]), "test_rows": result["rows"], "correct": result["correct"],
        "parameters": len(final.parameters)//8, "state_bytes": len(final.state_bytes),
        "parameter_sha256": digest(final.parameters), "state_sha256": digest(final.state_bytes),
        "first_head": prefix, "trained_head": head, "test_scores_sha256": score_digest,
        "uninterrupted_matches": True, "replay_matches": True, "edited_scores_match": True,
        "edited_replay_rejected": True, "delta": report, "programs": programs,
    }
    unique_write(out/"evidence.json", (json.dumps(evidence, indent=2, sort_keys=True)+"\n").encode())
    return evidence
