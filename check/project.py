#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create a separate Boros consumer and check positive and negative Rattle verdicts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rejects(command, directory, *messages):
    run = subprocess.run(
        command, cwd=directory, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if run.returncode == 0 or not all(text in run.stdout for text in messages):
        print(run.stdout[-5000:])
        raise RuntimeError(f"Expected rejection containing {messages!r}")


def check(rattle, work, artifacts):
    app = work / "forecast"
    create = ["sh", ROOT / "scripts/new-project.sh", rattle]
    subprocess.run([*create, app.name], cwd=work, check=True)
    main = app / "src/main.rt"
    source = main.read_text()
    for name in (".bazelversion", "MODULE.bazel.lock"):
        if digest(app / name) != digest(ROOT / name):
            raise RuntimeError(f"Different {name}")
    for name, target in (("boros", ROOT), ("rattle", rattle / "rattle")):
        link = app / "third_party" / name
        if not link.is_symlink() or link.readlink().is_absolute() or link.resolve() != target:
            raise RuntimeError(f"Expected a relative link to {name}")
    rejects([*create, app], work, "destination already exists")
    broken = work / "broken"
    broken.symlink_to("missing")
    rejects([*create, broken], work, "destination already exists")
    if main.read_text() != source or broken.readlink() != Path("missing") or broken.exists():
        raise RuntimeError("Changed an existing destination")
    print("Checked external module links, lockfile and destination guards.", flush=True)

    version = subprocess.check_output(["bazel", "--version"], cwd=app, text=True).strip()
    if version != "bazel " + (ROOT / ".bazelversion").read_text().strip():
        raise RuntimeError("Bazel version mismatch")
    verify = ["sh", "verify.sh", work / "base"]
    program = app / "bazel-bin/forecast"

    def positive():
        subprocess.run(verify, cwd=app, check=True)
        if digest(program) != digest(program.with_suffix(".verdict")):
            raise RuntimeError("Verdict mismatch")
        if program.with_suffix(".verdict.axioms").exists():
            raise RuntimeError("Unexpected axiom list")
        subprocess.run([program], cwd=work, check=True, timeout=30)
        return digest(program)

    original = positive()
    expected = "if value != 4.84375"
    if source.count(expected) != 1:
        raise RuntimeError("Update the negative control for the forecast")
    try:
        main.write_text(source.replace(expected, "if value != 5.0"))
        rejects(verify, app, "Checking the theorem", "goal returns-then-value-ne")
        print("Rattle rejected an incorrect prediction.", flush=True)
    finally:
        main.write_text(source)
    if positive() != original:
        raise RuntimeError("Restoring the prediction changed the executable")
    if artifacts:
        shutil.copy2(program, artifacts / "forecast")
        report = {
            "target": "x86_64-linux",
            "bazel": version,
            "rattle_revision": (ROOT / "RATTLE_REVISION").read_text().strip(),
            "compiler_sha256": digest(rattle / "rattle/build/rattle"),
            "source_sha256": digest(main),
            "verdict_executable_sha256": original,
            "exit_code": 0,
            "rejected_prediction": 5.0,
            "restored_hash_matches": True,
        }
        (artifacts / "project.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Restored the external project and reproduced the verdict executable.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle", type=Path)
    parser.add_argument("--artifacts", type=Path, help="New directory for executable and evidence")
    args = parser.parse_args()
    os.environ["BOROS_STRICT_TOOLCHAIN"] = "1"
    if args.artifacts:
        args.artifacts.mkdir()
    with tempfile.TemporaryDirectory(prefix="boros-project-") as scratch:
        check(args.rattle.resolve(), Path(scratch), args.artifacts)


if __name__ == "__main__":
    main()
