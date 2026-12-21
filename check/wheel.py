#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline wheel, installation, verdict and cross-process training checks."""

import argparse
import base64
from email.parser import BytesParser
import hashlib
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from runtime import check_digits

ROOT = Path(__file__).resolve().parents[1]
TARGETS = runpy.run_path(str(ROOT / "boros_run/_programs.py"))["TARGETS"]
PIP = [sys.executable, "-I", "-B", "-m", "pip"]


def command(args, cwd, *, env=None, rejected=None):
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=180)
    output = result.stdout + result.stderr
    if (rejected is None and result.returncode != 0) or (
            rejected is not None and (result.returncode == 0 or rejected not in output)):
        raise AssertionError((args, result.returncode, output[-1800:]))
    return result.stdout.strip()


def audit(wheel):
    with ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert len(names) == len(archive.infolist())
        [info] = [p.split("/")[0] for p in names if p.endswith(".dist-info/RECORD")]
        metadata = BytesParser().parsebytes(archive.read(f"{info}/METADATA"))
        assert metadata["Name"] == "boros-rattle" and metadata["Requires-Python"] == ">=3.11"
        assert metadata["Provides-Extra"] == "signing"
        assert metadata.get_all("License-File") == ["LICENSE", "NOTICE"]
        assert all(name.split("/")[0] in (info, "boros", "boros_run") for name in names)
        record = f"{info}/RECORD"
        unseen = names.copy()
        for line in archive.read(record).decode().splitlines():
            name, digest, length = line.split(",")
            unseen.remove(name)
            if name == record:
                assert digest == length == ""
                continue
            data = archive.read(name)
            expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            assert digest == "sha256=" + expected and int(length) == len(data)
        assert not unseen
        base = "boros_run/_data/"
        binaries = {base + "runtime/" + name for name in TARGETS}
        assert {p for p in names if archive.getinfo(p).external_attr >> 16 & 0o111} == binaries
        for name, target in TARGETS.items():
            pin = (ROOT / target / "verdict.sha256").read_bytes()
            assert archive.read(base + target + "/verdict.sha256") == pin
            assert hashlib.sha256(archive.read(base + "runtime/" + name)).hexdigest() == pin.decode().strip()
    print(f"Wheel records and {len(binaries)} executable verdicts match. SHA-256 "
          f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}", flush=True)


FIT = """
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import boros
from boros import Sequential, optim
from boros_run._resources import ROOT
assert version("boros-rattle") == boros.__version__
assert find_spec("verify") is None and find_spec("examples") is None
assert find_spec("cryptography") is None and find_spec("torch") is None
m = Sequential(2, 80, 2, classifier=True, optimizer=optim.AdamW(.02), loss="cross_entropy")
x = [[0,0], [0,1], [1,0], [1,1]]
y = [0,1,1,0]
data = m.prepare(x, y)
assert m.fit(data, epochs=55).predict(x) == y
m.fit(data, epochs=25).save("first.bnet")
m.fit(data, epochs=55).save("full.bnet")
Path("xor.csv").write_text("0,0,0\\n0,1,1\\n1,0,1\\n1,1,0\\n")
p = boros.tensor(3, requires_grad=True)
trace = optim.SGD([p], lr=.25).run([p*p, p*p])
assert trace.losses == (9, 2.25) and p.item() == .75
head = trace.save("sequence.bgraph")
assert boros.GraphRun.load("sequence.bgraph", expect=head) == trace
print(ROOT / "runtime")
"""


def test(tmp, verified, interpreter, archive):
    build = [sys.executable, "-I", "-B", ROOT / "scripts/boros_wheel.py"]
    env = os.environ.copy()
    if verified:
        env["BOROS_BIN_DIR"] = str(verified.resolve())
    direct = Path(command([*build, tmp / "first"], tmp, env=env))
    audit(direct)
    command([*build, tmp / "first"], tmp, env=env, rejected="File exists")
    command([*PIP, "wheel", "--no-index", "--no-deps", "--wheel-dir", tmp / "second", ROOT],
            tmp, env=env)
    assert direct.read_bytes() == (tmp / "second" / direct.name).read_bytes()
    # Install into a new dependency-free venv and run from outside the checkout.
    venv = tmp / "fresh environment"
    command([interpreter, "-I", "-B", "-m", "venv", "--without-pip", venv], tmp)
    python = venv / "bin/python"
    install = [*PIP, "--python", python]
    command([*install, "install", "--no-compile", "--no-index", "--no-deps", direct], tmp)
    command([*install, "check"], tmp)
    binary = venv / "bin/boros"
    assert len(command([binary, "doctor"], tmp).splitlines()) == len(TARGETS)
    runtime = Path(command([python, "-I", "-B", "-c", FIT], tmp))
    spiral = command([python, "-I", "-B", ROOT / "examples/graph/spirals.py"], tmp)
    assert "Held-out accuracy" in spiral
    command([python, "-I", "-B", ROOT / "check/checkpoints.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/vision.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/conv1d.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/attention.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/transport.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/dense_data.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/session.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/schedulers.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/param_groups.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/initialization.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/robust.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/where.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/reductions.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/transformer.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/recurrent.py"], tmp)
    command([python, "-I", "-B", ROOT / "check/packed.py"], tmp)
    assert runtime.resolve().is_relative_to(venv.resolve())
    command([binary, "resume", "first.bnet", "xor.csv", "--epochs", "30", "--out", "end.bnet"], tmp)
    assert (tmp / "end.bnet").read_bytes() == (tmp / "full.bnet").read_bytes()
    command([binary, "verify", "end.bnet", "xor.csv", "--expanded"], tmp)
    command([venv / "bin/boros-run", "--help"], tmp, rejected="signing extra")
    from starter import installed
    installed(binary, tmp)
    check_digits(tmp, binary, archive, False)
    for name in ("dense_net", "verify", "graph", "graph_session"):
        program = runtime / name
        original = program.read_bytes()
        program.write_bytes(original + b"!")
        command([binary, "doctor"], tmp, rejected="pinned verdict")
        command([*build, tmp / "altered", "--verified", runtime], tmp, rejected="pinned verdict")
        assert not (tmp / "altered").exists()
        program.write_bytes(original)
    command([*install, "uninstall", "-y", "boros-rattle"], tmp)
    assert not binary.exists() and not (runtime / "verify").exists()
    print("Offline pip build, clean install, AdamW resume, replay, tamper controls and removal passed")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--verified", type=Path)
    args.add_argument("--interpreter", type=Path, default=Path(sys.executable))
    args.add_argument("--archive", type=Path, help="optional Optdigits ZIP for offline demo")
    options = args.parse_args()
    os.environ.pop("BOROS_BIN_DIR", None)
    os.environ.pop("PYTHONPATH", None)
    os.environ.update(PIP_NO_CACHE_DIR="1", PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INDEX="1")
    with TemporaryDirectory(prefix="boros-install-") as directory:
        test(Path(directory), options.verified, options.interpreter, options.archive)
