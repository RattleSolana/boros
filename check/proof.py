#!/usr/bin/env python3
"""Check the positive and negative whole-program verdicts in a fresh workspace."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = ["linalg", "checkpoint", "boros", "backward", "parallel", "sequential"]
PROGRAMS = [
    "examples/products",
    "examples/regression",
    "examples/workflow",
    "examples/replay",
    "examples/pullback",
    "examples/threads",
    "examples/sequential_fit",
    "examples/sequential_fit/verify_net",
    "verify",
]
# Each edit must fail for a specific reason. A compiler crash, an unrelated
# type error or an unavailable dependency cannot pass these controls.
CONTROLS = [
    (
        "linalg/src/lib.rt",
        "xs[i] * ys[i]",
        "xs[i] * ys[0]",
        "lists.get_elem? known.args.ys.now known.loop-i.i",
        "wrong dot index",
    ),
    (
        "linalg/src/lanes.rt",
        "acc = acc + p;",
        "acc = acc + acc;",
        "rw exact at known.add-acc.ensures.value",
        "missing SIMD products",
    ),
    (
        "linalg/specs/Lib.antt",
        "summed_bound = fin false 1 (pos 1006)",
        "summed_bound = fin false 1 (pos 1005)",
        "val (with_sign false x) ≤ val specs.summed_bound",
        "too small an accumulator bound",
    ),
    (
        "checkpoint/src/lib.rt",
        'b"BOROSLN1"',
        'b"BOROSLN2"',
        "goal returns-clause-accepts",
        "wrong checkpoint version",
    ),
    (
        "examples/products/src/main.rt",
        "let y = [3.0, 4.0];",
        "let y = [3.0];",
        "goal dot-d-requires-clause-lengths",
        "unequal input lengths",
    ),
    (
        "examples/products/src/main.rt",
        "z[1] != 17.0",
        "z[1] != 18.0",
        "goal returns-then-deref-ne",
        "wrong expected matrix entry",
    ),
    (
        "examples/regression/src/main.rt",
        "w[0] != 1.875",
        "w[0] != 1.5",
        "goal returns-then-deref-ne",
        "wrong trained weight",
    ),
    (
        "boros/src/lib.rt",
        "if self.cols != other.rows { return None; }",
        "if self.cols == other.rows { return None; }",
        "goal matmul_lanes-xs-requires-clause-shape",
        "reversed Tensor shape guard",
    ),
    (
        "examples/workflow/src/main.rt",
        "loss != 0.009765625",
        "loss != 0.0390625",
        "goal returns-then-loss-ne-2",
        "incorrect loss after resuming through Linear",
    ),
    (
        "examples/replay/src/main.rt",
        "if start.check_transition(&x, &y, 0.125, 1, &bytes)",
        "if start.check_transition(&x, &y, 0.234375, 1, &bytes)",
        "goal returns-then-check_transition",
        "incorrect rejection of an equivalent training schedule",
    ),
    (
        "backward/src/lib.rt",
        "if 0.0 < value { grad }",
        "if 0.0 <= value { grad }",
        "result ≡ specs.select value grad",
        "wrong ReLU slope at zero",
    ),
    (
        "parallel/src/lib.rt",
        "Some((fitted_left, fitted_right))",
        "Some((fitted_right, fitted_left))",
        "goal returns-clause-accepts",
        "swapped threaded fit outcomes",
    ),
    (
        "sequential/src/lib.rt",
        "out.as_mut_slice().reverse();",
        "out.as_mut_slice().reverse(); out.as_mut_slice().reverse();",
        "goal returns-clause-accepts",
        "reversed layer order after backpropagation",
    ),
    (
        "examples/sequential_fit/verify_net/src/main.rt",
        "sequential::check_transition(layers, &batches, tail)",
        "batches.as_mut_slice().reverse(); sequential::check_transition(layers, &batches, tail)",
        "goal returns-clause-sound",
        "reversed input batch order during network replay",
    ),
    (
        "verify/src/main.rt",
        "copy_chunk_at(packet, 8);",
        "copy_chunk_at(packet, 0);",
        "goal returns-clause-sound",
        "reading the learning rate from the packet header",
    ),
]


def sample(program):
    if program == "examples/sequential_fit/verify_net":
        start = b"BOROSLN1\x01\x01" + struct.pack("<dd", 1.0, 0.0)
        batch = struct.pack("<4B3d", 1, 1, 1, 0, 0.125, 1.0, 3.0)
        finish = b"BOROSLN1\x01\x01" + struct.pack("<dd", 1.5, 0.5)
        return struct.pack("<4sBBH", b"SEQ1", 1, 0, 1) + start + batch + finish
    if program == "verify":
        # A literal request independent of the user-facing packet writer.
        layer = b"BOROSLN1\x01\x01"
        return (
            struct.pack("<4sBBBBd", b"SGD1", 2, 1, 1, 4, 0.125)
            + layer + bytes(16)
            + struct.pack("<4d", 1, -1, 3, -1)
            + layer + struct.pack("<dd", 1.875, 0.9375)
        )
    return b""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(rattle, work, artifacts):
    tree = work / "src"
    tree.mkdir()
    for name in (".bazelversion", "MODULE.bazel", "MODULE.bazel.lock"):
        shutil.copyfile(ROOT / name, tree / name)
    for folder in LIBRARIES + PROGRAMS:
        # Some examples contain additional, separately named Bazel targets.
        if not (tree / folder).exists():
            shutil.copytree(ROOT / folder, tree / folder)
    (tree / "third_party").mkdir()
    (tree / "third_party/rattle").symlink_to(rattle / "rattle", target_is_directory=True)
    bazel = ["bazel", "--ignore_all_rc_files", "--batch", f"--output_base={work / 'base'}"]
    pinned = "bazel " + (tree / ".bazelversion").read_text().strip()
    version = subprocess.check_output(["bazel", "--version"], text=True, cwd=tree).strip()
    if version != pinned:
        raise RuntimeError(f"Expected {pinned}, found {version}")
    print(f"Checking proofs with {version} and a fresh output base", flush=True)
    build = bazel + ["build", "--jobs=1", "--lockfile_mode=error", "--color=no"]
    build += ["//" + name for name in LIBRARIES + PROGRAMS]

    def positive():
        subprocess.run(build, cwd=tree, check=True)
        hashes = {}
        for program in PROGRAMS:
            target = Path(program).name
            path = tree / "bazel-bin" / program / target
            verdict = path.with_suffix(".verdict")
            if (
                not verdict.is_file()
                or verdict.stat().st_size == 0
                or digest(path) != digest(verdict)
            ):
                raise RuntimeError(f"{target} does not match the verdict executable")
            if path.with_suffix(".verdict.axioms").exists():
                raise RuntimeError(f"Unexpected axiom list for {target}")
            subprocess.run([str(path)], cwd=work, input=sample(program), check=True, timeout=30)
            hashes[target] = digest(path)
            if program in ("verify", "examples/sequential_fit/verify_net"):
                pinned = (ROOT / program / "verdict.sha256").read_text().strip()
                if hashes[target] != pinned:
                    raise RuntimeError("Verifier changed. Review the new verdict before updating its pin.")
            print(f"Verdict executable {target} returned 0, SHA-256 {hashes[target]}", flush=True)
        return hashes

    before = positive()
    for filename, good, bad, expected, label in CONTROLS:
        path = tree / filename
        source = path.read_text()
        if source.count(good) != 1:
            raise RuntimeError(f"Update the negative control for {label}")
        try:
            path.write_text(source.replace(good, bad))
            run = subprocess.run(
                build, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            if (
                run.returncode == 0
                or expected not in run.stdout
                or "Checking the theorem" not in run.stdout
            ):
                print(run.stdout[-6000:])
                raise RuntimeError(f"Expected theorem failure for {label} with {expected!r}")
            print(f"Rejected {label} as expected", flush=True)
        finally:
            path.write_text(source)
    if positive() != before:
        raise RuntimeError("Restored source changed the executable hash")
    if artifacts:
        for program in PROGRAMS:
            target = Path(program).name
            shutil.copy2(tree / "bazel-bin" / program / target, artifacts / target)
        report = {
            "target": "x86_64-linux",
            "bazel": version,
            "rattle_revision": (ROOT / "RATTLE_REVISION").read_text().strip(),
            "compiler_sha256": digest(rattle / "rattle/build/rattle"),
            "libraries": LIBRARIES,
            "verdict_executables_sha256": before,
            "exit_code": 0,
            "restored_hashes_match": True,
            "negative_controls": [
                {"file": path, "mutation": label, "matched": matched}
                for path, _, _, matched, label in CONTROLS
            ],
        }
        (artifacts / "proofs.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle", type=Path)
    parser.add_argument(
        "--artifacts", type=Path, help="New directory for proof-enabled executables"
    )
    args = parser.parse_args()
    os.environ["BOROS_STRICT_TOOLCHAIN"] = "1"
    rattle = args.rattle.resolve()
    subprocess.run(["sh", str(ROOT / "scripts/check-rattle.sh"), str(rattle)], check=True)
    if args.artifacts:
        args.artifacts.mkdir()
    with tempfile.TemporaryDirectory(prefix="boros-proof-") as scratch:
        check(rattle, Path(scratch), args.artifacts)


if __name__ == "__main__":
    main()
