#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the signed handoff CLI with fresh local keys and isolated directories."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .handoff import STAGES, XOR, dataset, recipe
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from examples.handoff.handoff import STAGES, XOR, dataset, recipe
from boros import Sequential, load
from boros_run.records import decode_record, digest, encode, require
from boros_run.signing import generate, private_key, sign

CLI = Path(__file__).resolve().with_name("handoff.py")


def invoke(cwd, *args, reject=None):
    result = subprocess.run([sys.executable, "-B", CLI, *map(str, args)], cwd=cwd,
                            capture_output=True, text=True, timeout=300)
    if reject:
        require(result.returncode == 2 and not result.stdout and reject in result.stderr,
                f"expected rejection for {reject!r}, got {result!r}")
        if reject == "verify_net rejected":
            print(f"{args[0]} rejected the signed result because replay found different parameters.")
        else:
            print(f"{args[0]} rejected the receipt ({reject})")
    else:
        require(result.returncode == 0, result.stderr)
    return result.stdout.strip()


def copy_receipt(stage, dest):
    # Only the signed model and public key cross directories. The coordinator
    # passes its independently recorded head, never one derived on receipt.
    model, owner, head = stage
    return (shutil.copyfile(model, dest / model.name),
            shutil.copyfile(owner, dest / model.with_suffix(".hex").name), head)


def audit(cwd, stages, options, reject=None):
    inputs = [arg for stage in stages for arg in ("--stage", *stage)]
    return invoke(cwd, "audit", "--epochs", 120, *inputs, *options, reject=reject)


def wrong_result(cwd, stage, signer):
    # The authorized worker signs an incorrect final bias. Authentication and
    # the head check both succeed, so only replay can catch this discrepancy.
    model, owner, _ = stage
    body = decode_record(model.read_bytes())["body"]
    parameters = bytearray.fromhex(body["parameters"])
    parameters[-8] ^= 1
    body["parameters"] = parameters.hex()
    wrong = cwd / "wrong.bnet"
    wrong.write_bytes(encode(sign(private_key(signer), "network", body)))
    pin = digest(wrong.read_bytes())
    load(wrong, owner=owner, expect=pin)
    print("One-bit edit signed by the assigned worker. Signature and new pin accepted.")
    return wrong, owner, pin


def check_digits(cwd, stages, signer, digits):
    model, owner, pin = stages[-1]
    original = load(model, owner=owner, expect=pin)
    wrong = wrong_result(cwd, stages[-1], signer)
    candidate = load(wrong[0], owner=owner, expect=wrong[2])
    x, _ = dataset(digits, test=True)
    require(original.predict(x) == candidate.predict(x), "an edited prediction changed")
    pairs = zip(original.scores(x), candidate.scores(x), strict=True)
    changed = sum(a != b for row, other in pairs for a, b in zip(row, other, strict=True))
    require(changed == 1644, "unexpected number of changed scores")
    print(f"All {len(x):,} predicted labels stayed the same. {changed:,} raw scores changed.")
    audit(cwd, [*stages[:-1], wrong], ["--digits", digits], "verify_net rejected")
    report = candidate.diagnose(*dataset(digits))
    require(report["changed_bits"] == 1
            and report["expected_sha256"] == digest(original.parameters),
            "unexpected replay difference")
    bit = report["changes"][0]
    require((bit["byte_offset"], bit["bits_in_value"], bit["layer"], bit["field"], bit["output"])
            == (38492, [0], 2, "bias", 9), "wrong diagnosis")
    print("Replay found bit 0 of byte 38,492 in the second layer's bias for digit 9.")


def negative_checks(cwd, stages, signer, next_key):
    first, second, third, last = stages
    model, owner, head = second
    outgoing = cwd / "unexpected.bnet"

    def refuse(stage, reason, epochs=40):
        path, public, pin = stage
        invoke(cwd, "advance", path, "--owner", public, "--expect", pin, "--completed", 40,
               "--epochs", epochs, "--sign-with", next_key,
               "--out", outgoing, reject=reason)
        require(not outgoing.exists(), "a rejected assignment wrote a model")

    refuse((model, first[1], head), "invalid network signature")
    refuse((model, owner, first[2]), "checkpoint differs from the pinned head")
    refuse(second, "assignment must cover the next 40 epochs", epochs=39)
    audit(cwd, [first, second, second, last], [], "expected distinct signers")
    audit(cwd, [first, third, second, last], [], "unexpected cumulative schedule")

    # These inputs have valid signatures, pins and arithmetic. Each violates
    # one part of the assignment that a generic replay alone cannot enforce.
    initial, phase = recipe(None)
    different = Sequential(2, 8, 2, classifier=True, scale=2).fit(*XOR, **asdict(phase))
    changed = initial.fit(*XOR, epochs=1, lr=0.05, batch_size=4, shuffle_seed=1709)
    changed = changed.fit(*XOR, epochs=39, lr=phase.lr)
    reversed_rows = tuple(rows[::-1] for rows in XOR)
    reordered = initial.fit(*reversed_rows, **asdict(phase))
    for name, candidate, data, reason in (
        ("scale", different, XOR, "unexpected model configuration"),
        ("rate", changed, XOR, "unexpected cumulative schedule"),
        ("order", reordered, reversed_rows, "the ordered training data differs"),
    ):
        candidate.verify(*data)
        path = cwd / f"{name}.bnet"
        receipt = path, owner, candidate.save(path, sign_with=signer)
        refuse(receipt, reason)
        if name == "rate":
            audit(cwd, [first, receipt, third, last], [], reason)

    receipt = wrong_result(cwd, second, signer)
    refuse(receipt, "verify_net rejected")
    audit(cwd, [first, receipt, third, last], [], "verify_net rejected")


def exercise(root, digits):
    if os.environ.get("BOROS_BIN_DIR"):
        os.environ["BOROS_BIN_DIR"] = str(Path(os.environ["BOROS_BIN_DIR"]).resolve())
    options = ["--digits", digits] if digits else []
    auditor = root / "auditor"
    auditor.mkdir()
    stages = []
    for completed in STAGES:
        role = root / str(completed)
        role.mkdir()
        generate(role / "key")
        path = role / f"{completed}.bnet"
        if not stages:
            args = ["init"]
        else:
            model, owner, head = copy_receipt(stages[-1], role)
            args = ["advance", model, "--owner", owner, "--expect", head,
                    "--completed", completed - 40, "--epochs", 40]
        pin = invoke(role, *args, "--sign-with", "key", "--out", path, *options)
        require(digest(path.read_bytes()) == pin, "wrong checkpoint head from sender")
        stages.append(copy_receipt((path, role / "key/public.hex", pin), auditor))
    report = audit(auditor, stages, options)
    print(report)
    if digits:
        expected = "728e7717ea9e36429870b1809fff98b286a457fd413ef94c5247278e821580e9"
        require("7200 updates" in report and "1732/1797" in report, "unexpected Optdigits run")
    else:
        expected = "181a8c410abf0ad35511e63673352ff054b79f7fe2b4c363d84443c9339397b5"
        require("120 updates" in report and "4/4" in report, "unexpected XOR run")
    require(expected in report, "parameter digest differs from the reference run")
    if digits:
        check_digits(auditor, stages, root / "120/key", digits)
    else:
        negative_checks(auditor, stages, root / "40/key", root / "80/key")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--digits", type=Path, help="use an existing Optdigits CSV directory")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="boros-handoff-") as tmp:
        exercise(Path(tmp), args.digits.resolve() if args.digits else None)
