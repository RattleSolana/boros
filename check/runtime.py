#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise a relocated offline package from outside the Boros checkout."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def run(command, cwd, *, reject=None):
    env = os.environ.copy()
    env.pop("BOROS_BIN_DIR", None)
    result = subprocess.run(command, cwd=cwd, env=env, text=True,
                            capture_output=True, timeout=90)
    if reject is not None:
        if result.returncode != 2 or reject not in result.stderr:
            raise AssertionError((command, result.stderr))
    elif result.returncode:
        raise AssertionError((command, result.stderr))
    return result.stdout.strip()


def check_digits(tmp, binary, archive, signed):
    # Exercise failure paths offline, even when a real dataset was not supplied.
    bad = tmp / "wrong.zip"
    bad.write_bytes(b"not the pinned dataset")
    run([binary, "digits", "--out", tmp, "--archive", bad], tmp, reject="new output")
    out = tmp / "digits"
    run([binary, "digits", "--out", out, "--archive", bad], tmp, reject="archive digest")
    if out.exists():
        raise AssertionError("published a partial demo")
    if archive is None:
        return
    args = ["--handoff"] if signed else []
    run([binary, "digits", "--out", out, "--archive", archive.resolve(), *args], tmp)
    report = json.loads((out / "evidence.json").read_bytes())
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()
             if p.name != "evidence.json"}
    expected = {"train.csv", "test.csv", "digits.bin", "first.bnet", "trained.bnet",
                "deliberately-wrong.bnet", "digits.html"}
    if set(files) != expected or report["files"] != files:
        raise AssertionError("incomplete demo or evidence mismatch")
    if (report["signed_handoff_checked"] != signed or not report["edit_rejected"]
            or report["difference"]["changed_bits"] != 1 or report["changed_labels"]
            or report["changed_scores"] != 1644 or report["metrics"]["correct"] != 1732):
        raise AssertionError("unexpected reproduction")
    run([binary, "verify", out / "trained.bnet", out / "train.csv"], tmp)
    run([binary, "verify", out / "deliberately-wrong.bnet", out / "train.csv"],
        tmp, reject="verify_net rejected")
    print("Relocated digit demo reproduced and rechecked the one-bit result")


SNAPSHOT = """
import sys
sys.path.insert(0, sys.argv[1])
import boros as b

b.manual_seed(1234)
m = b.nn.Sequential(b.nn.Linear(2, 7), b.nn.Dropout(.2), b.nn.Tanh(), b.nn.Linear(7, 2))
opt = b.optim.AdamW(m.parameters(), lr=.02)
x = b.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
def step():
    opt.zero_grad()
    b.nn.functional.cross_entropy(m(x), [0, 1, 1, 0]).backward()
    opt.step()

if sys.argv[2] == "first":
    for _ in range(9):
        step()
    print(b.save_checkpoint("part.safetensors", m, opt, metadata={"cursor": "9"}))
    output = "continued.safetensors"
else:
    info = b.load_checkpoint("part.safetensors", m, opt, expect=sys.argv[2])
    assert info == {"cursor": "9"}
    output = "restored.safetensors"

for _ in range(7):
    step()
b.save_checkpoint(output, m, opt)
"""


def test(tmp, directory, archive, receiver_python=None):
    package = [sys.executable, "-I", "-B", ROOT / "scripts/package-runtime.py"]
    if directory:
        package += ["--verified", directory.resolve()]
    run([*package, "--check"], tmp)
    first = tmp / "kit"
    run([*package, first], tmp)
    run([*package, first], tmp, reject="File exists")
    copy = tmp / "portable runtime"
    first.rename(copy)
    manifest = (copy / "SHA256SUMS").read_bytes()
    run(["sha256sum", "-c", "SHA256SUMS"], copy)
    run([*package, first], tmp)
    if manifest != (first / "SHA256SUMS").read_bytes():
        raise AssertionError("bundle depends on its location")
    if any(p.is_symlink() or p.name.endswith(".key") for p in first.rglob("*")):
        raise AssertionError("unexpected file in runtime")
    if any(str(d).encode() in manifest for d in (ROOT, tmp)):
        raise AssertionError("manifest contains absolute paths")
    start = run([sys.executable, "-I", "-B", "-c", SNAPSHOT, first, "first"], tmp)
    run([receiver_python or sys.executable, "-I", "-B", "-c", SNAPSHOT, copy, start], tmp)
    if (tmp/"continued.safetensors").read_bytes() != (tmp/"restored.safetensors").read_bytes():
        raise AssertionError("different graph snapshot after relocation")
    print("Restored optimizer, dropout and generator produced an identical graph snapshot")
    trainer = first / "bin/boros"
    receiver = copy / "bin/boros"
    # A public entry point must resolve its own package and keep the caller's cwd.
    link = tmp / "try-boros"
    link.symlink_to(receiver)
    run([link, "doctor"], tmp)
    signed = importlib.util.find_spec("cryptography") is not None
    from starter import installed
    installed(link, tmp)
    check_digits(tmp, link, archive, signed)
    shutil.copyfile(copy / "examples/csv/train.csv", tmp / "data.csv")
    shutil.copyfile(copy / "examples/csv/predict.csv", tmp / "x.csv")
    options = ["--outputs", "1", "--seed", "0", "--lr", ".25"]
    auth, sign = [], []
    if signed:
        run([first / "bin/boros-run", "keygen", "signer"], tmp)
        # Both pinned Linear executables must resolve inside the relocated kit.
        run([copy / "bin/boros-run", "demo", "--out", "signed-demo"], tmp)
        shutil.copyfile(tmp / "signer/public.hex", tmp / "trusted.hex")
        auth = ["--owner", "trusted.hex"]
        sign = ["--sign-with", "signer"]
    (tmp / "xor.csv").write_text("0,0,0\n0,1,1\n1,0,1\n1,1,0\n")
    wide_options = ["--classes", "2", "--hidden", "80", "--loss", "cross_entropy",
                    "--optimizer", "adamw", "--lr", ".02", "--batch-size", "128"]
    part = run([trainer, "train", "xor.csv", *wide_options, "--epochs", "25",
                "--out", "wide.bnet", *sign], tmp)
    joined = run([link, "resume", "wide.bnet", "xor.csv", "--epochs", "30",
                  "--out", "wide-end.bnet", "--expect", part, *auth, *sign], tmp)
    full = run([trainer, "train", "xor.csv", *wide_options, "--epochs", "55",
                "--out", "wide-full.bnet", *sign], tmp)
    if joined != full:
        raise AssertionError("AdamW state changed after relocation")
    run([link, "verify", "wide-end.bnet", "xor.csv", "--expect", joined, "--expanded", *auth], tmp)
    print("A second runtime resumed AdamW with matching moments, parameters and checkpoint digest")
    head = run([trainer, "train", "data.csv", *options, "--epochs", "4",
                "--out", "first.bnet", *sign], tmp)
    if head != hashlib.sha256((tmp / "first.bnet").read_bytes()).hexdigest():
        raise AssertionError("wrong checkpoint head")
    run([link, "verify", "first.bnet", "data.csv", "--expect", head, *auth], tmp)
    run([link, "diagnose", "first.bnet", "data.csv", "--expect", head, *auth], tmp)
    result = run([receiver, "predict", "first.bnet", "x.csv", "--expect", head, *auth], tmp)
    if result.splitlines() != ["2.8125", "-0.9375"]:
        raise AssertionError("wrong prediction after relocation")
    next_head = run([receiver, "resume", "first.bnet", "data.csv", "--out", "next.bnet",
                     "--expect", head, *auth, *sign], tmp)
    full = run([trainer, "train", "data.csv", *options, "--epochs", "5",
                "--out", "continuous.bnet", *sign], tmp)
    if next_head != full:
        raise AssertionError("checkpoint changed after relocation")
    run([link, "verify", "next.bnet", "data.csv", "--expect", head, *auth],
        tmp, reject="pinned head")
    if signed:
        run([first / "bin/boros-run", "keygen", "worker"], tmp)
        request = ["first.bnet", "data.csv", "--expect", head, *auth,
                   "--context", hashlib.sha256(b"task-1").hexdigest()]
        submitted = run([trainer, "submit", *request, "--sign-with", "worker",
                         "--out", "proposal"], tmp)
        verify = [link, "verify-submission", *request, "--worker", "worker/public.hex",
                  "--submission", "proposal"]
        if run(verify, tmp) != submitted:
            raise AssertionError("submission digest changed after relocation")
        run([*verify, "--epochs", "2"], tmp, reject="training settings")
        result = run([link, "predict", "proposal/candidate.bnet", "x.csv", "--expect", submitted,
                      "--owner", "worker/public.hex"], tmp)
        if result.splitlines() != ["2.90625", "-0.96875"]:
            raise AssertionError("wrong result after accepting the proposal")
        print("One runtime submitted a signed update and a second checked the parent and result")
    run(["sha256sum", "-c", "SHA256SUMS"], copy)
    run(["sha256sum", "-c", "SHA256SUMS"], first)
    (copy / "runtime/train_net").write_bytes(b"changed")
    run([link, "doctor"], tmp, reject="pinned verdict")
    run([*package[:4], "--verified", copy / "runtime", tmp / "unused"], tmp, reject="pinned")
    if (tmp / "unused").exists():
        raise AssertionError("published corrupt runtime")
    print("Relocated runtimes reproduced the same checkpoint and rejected a changed executable")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verified", type=Path)
    cli.add_argument("--receiver-python", type=Path, help="optional second interpreter for graph resume")
    cli.add_argument("--archive", type=Path, help="also run the full demo using the UCI ZIP")
    args = cli.parse_args()
    with TemporaryDirectory(prefix="boros-package-") as work:
        test(Path(work), args.verified, args.archive, args.receiver_python)


if __name__ == "__main__":
    main()
