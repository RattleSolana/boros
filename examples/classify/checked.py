# SPDX-License-Identifier: Apache-2.0
"""A checked Optdigits fit, replay, deliberate edit and offline visualization."""

import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from boros import Sequential, load
from boros.classification import assess, classify
from boros.data import csv_training
from boros_run.records import decode_record, digest, encode, require, unique_write
from .demo import dataset
from .export import export


SCORE_DIGEST = "c224a36ebe0ba1d4b8edf7fda58ba117f012a7b56939909e804e1fcff0fd7337"
SOURCE = "E. Alpaydin and C. Kaynak (1998), UCI Optdigits, https://doi.org/10.24432/C50P49"
LICENSE = "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/"


def score_bytes(scores):
    return b"".join(struct.pack("<10d", *row) for row in scores)


def edited_copy(path, out):
    # Recompute the unsigned file checksum. Checking only that checksum must
    # accept the example, so arithmetic replay has a real discrepancy to find.
    body = decode_record(path.read_bytes())["body"]
    payload = bytearray.fromhex(body["parameters"])
    payload[-8] ^= 1
    body["parameters"] = payload.hex()
    unique_write(out, encode({"body": body, "sha256": digest(encode(body))}))
    return load(out)


def inspect_edit(model, edited, training, test):
    scores = model.scores(test[0])
    raw = score_bytes(scores)
    require(digest(raw) == SCORE_DIGEST, "held-out scores changed")
    after = edited.scores(test[0])
    pairs = zip(struct.iter_unpack("<Q", raw),
                struct.iter_unpack("<Q", score_bytes(after)), strict=True)
    changed = [i % 10 for i, (a, b) in enumerate(pairs) if a != b]
    require(changed == [9] * 1644, "unexpected changed scores")
    labels = classify(model, test[0])
    require(labels == classify(edited, test[0]) == model.predict(test[0]), "a prediction changed")
    print(f"{len(changed):,} of {len(scores)*10:,} scores changed. No predicted labels changed.")
    try:
        edited.verify(*training)
    except ValueError as exc:
        if "verify_net rejected" not in str(exc):
            raise
    else:
        raise ValueError("the edited checkpoint passed replay")
    # Only the disputed checkpoint and training data go into diagnosis.
    report = edited.diagnose(*training)
    require(report["changed_bits"] == 1 and report["expected_sha256"] == digest(model.parameters),
            "replay did not recover the original model")
    bit = report["changes"][0]
    require((bit["byte_offset"], bit["bits_in_value"], bit["layer"], bit["field"], bit["output"])
            == (38492, [0], 2, "bias", 9), "unexpected difference location")
    print(f"Rejected the edit. Layer {bit['layer']}, bias {bit['output']}, "
          f"byte {bit['byte_offset']:,}, bit {bit['bits_in_value'][0]}.")
    return {"edit_rejected": True, "changed_scores": len(changed), "changed_labels": 0,
            "scores_sha256": digest(raw), "edited_scores_sha256": digest(score_bytes(after)),
            "difference": report}


def run(work, files):
    for name, data in files.items():
        unique_write(work / name, data)
    training = csv_training(work / "train.csv", 10, True)
    test = csv_training(work / "test.csv", 10, True)
    initial = Sequential(64, 64, 10, scale=16, classifier=True)
    first = initial.fit(*training, epochs=40, lr=.0625)
    head = first.save(work / "first.bnet")
    print(f"Saved {first.epochs} epochs and {first.updates:,} updates. Replaying before resume.",
          flush=True)
    resumed = load(work / "first.bnet", expect=head).fit(*training, epochs=80)
    path = work / "trained.bnet"
    final_head = resumed.save(path)
    model = load(path, expect=final_head)
    model.verify(*training)
    full = initial.fit(*training, epochs=120, lr=.0625)
    require(model == full and model.updates == 7200, "resuming changed training")
    print(f"Replayed {model.updates:,} updates. All {len(model.parameters):,} parameter bytes "
          "match uninterrupted training.")
    metrics = model.evaluate(*test)
    checked = assess(model, *test)
    require(all(metrics[key] == val for key, val in checked.items()), "label count mismatch")
    require((metrics["correct"], metrics["rows"]) == (1732, 1797), "unexpected accuracy")
    print(f"Held out  {metrics['correct']:,}/{metrics['rows']:,} ({metrics['accuracy']:.2%})")
    edited = edited_copy(path, work / "deliberately-wrong.bnet")
    report = inspect_edit(model, edited, training, test)
    # The browser reads the original classifier's 12-byte wrapper. Export checks
    # the full digest of both the wrapped model and the unmodified UCI test file.
    unique_write(work / "digits.bin", struct.pack("<8sI", b"BOROSDG1", model.epochs)
                 + model.parameters)
    export(work, work / "digits.html")
    report.update(source=SOURCE, license=LICENSE, epochs=model.epochs, updates=model.updates,
                  metrics=metrics, resumed_equals_continuous=True, original_verified=True,
                  parameters_sha256=digest(model.parameters))
    return report


def reproduce(out, archive=None, handoff=False):
    if out.exists() or out.is_symlink():
        raise ValueError("choose a new output directory")
    if handoff:
        try:
            from examples.handoff.check import exercise
        except ImportError as exc:
            raise ValueError("install boros_run/requirements.txt for --handoff") from exc
    files = dataset(archive)
    with TemporaryDirectory(prefix="boros-digits-") as tmp:
        work = Path(tmp)
        report = run(work, files)
        if handoff:
            print("Repeating with three local signing workers", flush=True)
            with TemporaryDirectory(prefix="boros-signers-") as keys:
                exercise(Path(keys), work)
        report["signed_handoff_checked"] = handoff
        report["files"] = {p.name: digest(p.read_bytes()) for p in sorted(work.iterdir())}
        unique_write(work / "evidence.json",
                     (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
        out.mkdir(mode=0o700)
        for path in sorted(work.iterdir()):
            unique_write(out / path.name, path.read_bytes())
    print(f"Open {out / 'digits.html'} offline. Inspect the run in {out / 'evidence.json'}.")
