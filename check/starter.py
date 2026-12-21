#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Boros starter projects, cross-engine replay and isolated source-only reruns."""

import csv
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if not sys.flags.isolated:
    sys.path.insert(0, str(ROOT))

from boros import Sequential, load, optim, portable, project
from boros import _tabular as table
from boros_run.records import digest

DEMO = "4848757c6675b2b3e93ce5eb402295bc399e86482711ec7368addbf5195ecc69"
PY = [sys.executable, "-B"]


def run(args, cwd, *, reject=None, native=True):
    env = os.environ.copy()
    if not native:
        env.pop("BOROS_BIN_DIR", None)
    result = subprocess.run(args, capture_output=True, text=True, cwd=cwd, env=env, timeout=60)
    if reject:
        if result.returncode != 2 or reject not in result.stderr or "Traceback" in result.stderr:
            raise AssertionError((result.returncode, result.stderr))
        return result.stderr
    if result.returncode:
        raise AssertionError((result.returncode, result.stderr))
    return json.loads(result.stdout)


def compare(a, b):
    return {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}


def installed(binary, tmp):
    """Also called from check/wheel.py and check/runtime.py with no source checkout."""
    native = tmp/"my first model"
    demo = run([binary, "project", "demo", "--out", native], tmp, native=False)
    assert demo["engine"] == "rattle" and demo["files"]["model.bnet"] == DEMO
    runner = [*PY, "-I", native/"boros.pyz"]
    check = run([*runner, "verify", native, "--expect", demo["report_sha256"]], tmp, native=False)
    assert check["engine"] == "portable" and check["report_sha256"] == demo["report_sha256"]
    other = tmp/"regenerated"
    run([*PY, "-I", native/"train.py", "--out", other, "--engine", "portable"], tmp, native=False)
    assert compare(native, other)
    print("The installed runner reproduced the starter checkpoint in a standalone project")


class Starter(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(prefix="boros-project-")
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        self.out = self.tmp/"run"
        self.file = self.tmp/"private.csv"

    def cli(self, *args, reject=None):
        return run([*PY, "-m", "boros", "project", *args], ROOT, reject=reject)

    def test_demo(self):
        live = self.cli("demo", "--out", self.out, "--engine", "rattle")
        head = live["report_sha256"]
        assert live["files"]["model.bnet"] == DEMO
        assert live["score"] == .95 and live["baseline_score"] == .44
        assert live["train_rows"] == 800 and live["test_rows"] == 200
        assert live["correct"] == 190 and live["updates"] == 500
        assert [p["prediction"] for p in live["examples"]] == ["inside", "outside"]
        assert self.out.stat().st_mode & 0o077 == 0
        assert (self.out/".gitignore").read_text() == "*\n"
        with ZipFile(self.out/"boros.pyz") as z:
            assert {"LICENSE", "NOTICE", "boros/portable.py"} <= set(z.namelist())
            assert all(n.endswith((".py", ".sha256")) or n in ("LICENSE", "NOTICE") for n in z.namelist())
        assert not any(str(ROOT).encode() in p.read_bytes() for p in self.out.iterdir())
        self.cli("demo", "--out", self.out, reject="new output")
        other = self.tmp/"portable"
        result = self.cli("demo", "--out", other, "--engine", "portable")
        assert result["engine"] == "portable" and "pending" in result["replay"]
        assert compare(self.out, other)
        assert self.cli("verify", other, "--expect", head, "--engine", "rattle") == live
        # A Python-only run must still require real verification after being loaded.
        model = load(other/"model.bnet", expect=DEMO)
        data = table.prepare(table.demo(), None)
        assert portable.replay(model, data.x, data.y) and model.replay_required
        assert model.verify(data.x, data.y) and not model.replay_required

        moved = self.tmp/"copied project"
        other.rename(moved)
        run([*PY, "-I", moved/"train.py", "--out", other], self.tmp, native=False)
        assert compare(moved, other)
        self.file.write_text("y,x\n0,0\n0.95,0.95\n")
        output = self.tmp/"answers.json"
        report = run([*PY, "-I", moved/"boros.pyz", "predict", moved, self.file, "--expect", head,
                      "--out", output], self.tmp, native=False)
        assert report["rows"] == 2 and report["engine"] == "portable"
        assert json.loads(output.read_bytes()) == {"predictions": ["inside", "outside"]}
        assert digest(output.read_bytes()) == report["predictions_sha256"]
        self.cli("predict", moved, self.file, "--expect", head, "--out", output, reject="File exists")

    def test_individual_updates(self):
        from examples.sequential_fit import trail
        self.cli("demo", "--out", self.out, "--engine", "portable")
        path = self.tmp/"circle.trail"
        script = ROOT/"examples/sequential_fit/trail.py"
        recorded = subprocess.check_output([*PY, script, "record", self.out/"model.bnet", path],
                                           text=True, timeout=15)
        raw = path.read_bytes()
        assert recorded.strip() == digest(raw)
        expected = json.loads(script.with_suffix(".json").read_bytes())
        assert run([*PY, script, "check", path, "--challenge"], self.tmp) == expected
        assert len(raw) == 258000
        with self.assertRaises(ValueError):
            trail.first_difference(raw[:-1])
        with self.assertRaises(ValueError):
            trail.first_difference(raw+b"\0")
        # An unrelated edit at another coordinate must work without the reference log.
        for step, offset in ((1, 0), (52, 99), (500, 515)):
            changed = bytearray(raw)
            pos = (step-1)*trail.SIZE+offset
            changed[pos] ^= 32
            diff = trail.first_difference(bytes(changed))
            assert diff["step"] == step and diff["file_byte"] == pos
            assert diff["first"]["mask"] == "00100000"

    def test_time_regression(self):
        # Extreme values belong exclusively to the last two timestamps.
        self.file.write_text("day,units,cost\n" + "".join(
            f"2026-03-{day:02},{i},{2*i+3}\n"
            for day in range(1, 11) for i in [day if day <= 8 else day*100]))
        options = ["--task", "regression", "--time", "day", "--features", "units", "--target", "cost"]
        result = self.cli("train", self.file, "--out", self.out, *options)
        assert result["test_rows"] == 2 and result["split"] == "chronological"
        assert result["metric"] == "root mean squared error" and result["warnings"]
        stats = json.loads((self.out/"transform.json").read_bytes())
        assert stats["inputs"][0][0] == 4.5 and stats["output"][0] == 12.0
        head = result["report_sha256"]
        verify = ["verify", self.out, "--expect", head, "--csv", self.file]
        assert self.cli(*verify, "--engine", "portable")["report_sha256"] == head
        self.file.write_text(self.file.read_text().replace("2003", "2004"))
        self.cli(*verify, reject="data differs")

    def test_private_groups(self):
        with self.file.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["customer", "size, cm", "group", "internal"])
            for i in range(50):
                for j in (-1, 1):
                    w.writerow([i, j*(i+1), "small" if j < 0 else "large", "IGNORE_PRIVATE_MARKER"])
        info = self.cli("inspect", self.file)
        assert info["rows"] == 100 and "name" not in info["columns"][0]
        assert info["columns"][1]["numeric"] == 100
        assert self.cli("inspect", self.file, "--names")["columns"][1]["name"] == "size, cm"
        args = ["train", self.file, "--task", "classification", "--group", "customer",
                "--features", "size, cm", "--target", "group", "--out", self.out]
        result = self.cli(*args)
        assert "IGNORE_PRIVATE_MARKER" not in str(result) and "small" not in str(result)
        assert not any(b"IGNORE_PRIVATE_MARKER" in p.read_bytes() for p in self.out.iterdir())
        assert result["split"] == "group" and result["test_rows"] == 20 and result["beats_baseline"]
        data = table.prepare(json.loads((self.out/"recipe.json").read_bytes()), self.file)
        assert not {abs(x[0]) for x in data.x}.intersection(abs(x[0]) for x in data.held_out)
        assert result == self.cli("verify", self.out, "--expect", result["report_sha256"], "--csv", self.file)
        self.cli("verify", self.out, "--expect", result["report_sha256"], reject="original CSV")
        self.cli("verify", self.out, "--expect", "0"*64, "--csv", self.file, reject="report digest")
        # Verification treats code as opaque bytes. Never execute a supplied training script.
        for p in self.out.iterdir():
            if p.name == ".gitignore":
                continue
            good = p.read_bytes()
            p.write_bytes(good[:-1]+bytes([good[-1] ^ 1]))
            self.cli("verify", self.out, "--expect", result["report_sha256"], "--csv", self.file, reject="differs")
            p.write_bytes(good)

    def test_bad_input(self):
        bad = [("x,x\n1,2\n", "unique columns"), ("x,y\n", "data row"), ("x,y\n1,2,3\n", "fields"),
               ("x,y\n1,2\nna,3\n", "finite number"), ("x,y\n1,2\nnan,3\n", "finite number"),
               ("x,y\n1,2\n1,1\n", "distinct split"), ("x,y\n1,1\n2,2\n3,3\n4,4\n", "target leakage")]
        for text, message in bad:
            self.file.write_text(text)
            self.cli("train", self.file, "--target", "y", "--features", "x", "--task", "regression",
                     "--out", self.out, reject=message)
            assert not self.out.exists()
        self.cli("train", self.file, "--target", "y", "--features", "x", "y", "--task", "classification",
                 "--out", self.out, reject="distinct")
        self.file.write_text("x,t,y\n1,1,one\n2,2,two\n3,3,three\n4,4,four\n")
        self.cli("train", self.file, "--target", "y", "--features", "x", "--time", "t",
                 "--task", "classification", "--out", self.out, reject="unseen class")

    def test_mismatched_program(self):
        # Native corruption must never cause fallback to the portable trainer.
        from boros import runtime
        bad = self.tmp/"bin"
        bad.mkdir()
        shutil.copy(runtime.executable("train_net"), bad)
        (bad/"train_net").chmod(0o700)
        with (bad/"train_net").open("ab") as f:
            f.write(b"!")
        env = dict(os.environ, BOROS_BIN_DIR=str(bad))
        result = subprocess.run([*PY, "-m", "boros", "project", "demo", "--out", self.out],
                                env=env, cwd=ROOT, text=True, capture_output=True, timeout=20)
        assert result.returncode == 2 and "pinned verdict" in result.stderr and not self.out.exists()

    def test_portability(self):
        generator = random.Random(73)
        for shape in [(1, 1), (2, 3, 2), (7, 12, 9, 3), (64, 4, 5)]:
            for mode in (True, False):
                if mode and shape[-1] == 1:
                    continue
                x = [[generator.random() for _ in range(shape[0])] for _ in range(19)]
                y = ([generator.randrange(shape[-1]) for _ in x] if mode else
                     [[generator.random() for _ in range(shape[-1])] for _ in x])
                m = Sequential(*shape, scale=1.5, classifier=mode)
                for seed in (None, 99):
                    opt = {"lr": .013, "epochs": 3, "batch_size": 7, "shuffle_seed": seed}
                    a = m.fit(x, y, **opt)
                    b = portable.fit(m, x, y, **opt)
                    assert b.replay_required and portable.replay(a, x, y)
                    assert a.parameters == b.parameters and b.verify(x, y)
                    assert a.predict(x) == portable.predict(b, x)
                    if not mode:
                        for u, v in zip(a.predict(x), portable.predict(b, x), strict=True):
                            assert struct.pack(f"<{len(u)}d", *u) == struct.pack(f"<{len(v)}d", *v)
        with self.assertRaises(ValueError):
            portable.fit(Sequential(2, 1, optimizer=optim.Adam()), [[1, 2]], [[1]])
        with self.assertRaises(ValueError):
            portable.fit(b, x, y)
        assert project._engine("portable") == "portable"


if __name__ == "__main__":
    unittest.main()
