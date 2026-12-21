#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise a standalone skill without a network, a checkout on sys.path or an installed wheel."""

import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".agents/skills/boros/scripts/start.py"
SKILL = runpy.run_path(str(SCRIPT))
PREFIX = "boros-" + SKILL["REVISION"] + "/"


def fixture():
    # Pin updates are deliberate. Test only the reviewed Python and verdict inputs.
    files = [ROOT/"LICENSE", ROOT/"NOTICE", ROOT/"verify/verdict.sha256",
             *(ROOT/"examples").rglob("verdict.sha256")]
    for name in ("boros", "boros_run", "verify"):
        files.extend((ROOT/name).rglob("*.py"))
    items = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in files}
    result = io.BytesIO()
    with ZipFile(result, "w") as archive:
        for name, data in items.items():
            archive.writestr(PREFIX + name, data)
        archive.writestr(PREFIX + "private.csv", b"not needed")
    return result.getvalue()


LAUNCH = """
import io, sys, runpy
from pathlib import Path
from unittest.mock import patch
script, archive, url = sys.argv[1:]
sys.argv = [script, "demo", "--out", "first"]
with patch("urllib.request.urlopen", return_value=io.BytesIO(Path(archive).read_bytes())) as fetch:
    runpy.run_path(script, run_name="__main__")
    fetch.assert_called_once_with(url, timeout=30)
"""


def test(folder):
    payload = fixture()
    source = folder/"source.zip"
    source.write_bytes(payload)
    destination = folder/"unpacked"
    SKILL["unpack"](payload, destination)
    assert not (destination/"private.csv").exists()
    for key in ("boros/portable.py", "boros/../wrong.py", "boros/fake.py"):
        attack = io.BytesIO()
        with ZipFile(attack, "w") as z:
            z.writestr(PREFIX+key, b"raise RuntimeError('altered fixture')")
        bad = folder/"invalid"
        try:
            SKILL["unpack"](attack.getvalue(), bad)
        except ValueError as exc:
            assert "source" in str(exc) and not bad.exists()
        else:
            raise AssertionError("accepted unexpected Python input")
    env = os.environ.copy()
    env.pop("BOROS_BIN_DIR", None)
    # Exclude site-packages even if the installer already has Boros.
    cmd = [sys.executable, "-I", "-S", "-B", "-c", LAUNCH, SCRIPT, source, SKILL["URL"]]
    results = json.loads(subprocess.check_output(cmd, env=env, cwd=folder, timeout=60))
    assert results["engine"] == "portable" and results["correct"] == 190
    report = (folder/"first/report.json").read_bytes()
    assert hashlib.sha256(report).hexdigest() == results["report_sha256"]
    print("Isolated skill trained the circle model, pinned all sources and rejected altered inputs")


NO_NETWORK = """
import runpy, sys
def deny(event, _args):
    if event.startswith("socket."):
        raise AssertionError("offline skill attempted network access")
sys.addaudithook(deny)
del sys.argv[0]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def offline(folder):
    # Build twice outside the checkout. A prior artifact must never be overwritten.
    tool = ROOT/"scripts/package-skill.py"
    python = [sys.executable, "-I", "-S", "-B"]
    cmd = [*python, tool]
    package = folder/"dist/boros.zip"
    output = subprocess.check_output(cmd, cwd=folder, text=True)
    original = package.read_bytes()
    assert output.split()[0] == hashlib.sha256(original).hexdigest()
    again = subprocess.run(cmd, cwd=folder, capture_output=True)
    assert again.returncode != 0 and package.read_bytes() == original
    subprocess.check_output([*cmd, "second.zip"], cwd=folder)
    assert (folder/"second.zip").read_bytes() == original

    target = folder/"upload"
    with ZipFile(package) as z:
        names = z.namelist()
        assert len(set(names)) == len(names)
        assert all(n.startswith("boros/") and ".." not in n.split("/") for n in names)
        assert all(n.endswith((".py", "/SKILL.md", "/openai.yaml", "/verdict.sha256",
                               "/LICENSE", "/NOTICE")) for n in names)
        z.extractall(target)
    installed = target/"boros"
    for name in ("SKILL.md", "agents/openai.yaml", "scripts/export.py"):
        assert (installed/name).read_bytes() == (SCRIPT.parents[1]/name).read_bytes()
    script = installed/"scripts/start.py"
    env = os.environ.copy()
    env.pop("BOROS_BIN_DIR", None)

    def run(*args):
        return json.loads(subprocess.check_output(
            [*python, "-c", NO_NETWORK, script, *args], cwd=folder, env=env, timeout=60))

    # The agent gets only the unpacked skill in a fresh workspace.
    result = run("demo", "--out", "second")
    head = result["report_sha256"]
    assert run("verify", "second", "--expect", head) == result
    assert result["engine"] == "portable" and result["correct"] == 190
    for name in ("model.bnet", "report.json", "boros.pyz"):
        assert (folder/"second"/name).read_bytes() == (folder/"first"/name).read_bytes()
    with ZipFile(folder/"second/boros.pyz") as runner:
        for name in runner.namelist():
            if name != "__main__.py":
                assert (script.parent/name).read_bytes() == runner.read(name)
    (folder/"points.csv").write_text("x,y\n0.1,0.2\n0.9,0.95\n")
    run("predict", "second", "points.csv", "--expect", head, "--out", "answers.json")
    assert json.loads((folder/"answers.json").read_bytes()) == {"predictions": ["inside", "outside"]}
    print(f"Offline ZIP reproduced the project and both predictions without network access ({len(original)} bytes)")

    # The transfer must not sweep up input, output, unrelated files or modified ignores.
    project = folder/"second"
    for extra in ("private.csv", "answers.json", ".gitignore", ".env"):
        (project/extra).write_bytes(b"SHOULD-STAY-PRIVATE")
    cmd = [*python, script.with_name("export.py"), project, "--expect", head, "--out"]
    out = folder/"model.zip"
    subprocess.check_output([*cmd, out], cwd=folder)
    original = out.read_bytes()
    assert b"SHOULD-STAY-PRIVATE" not in original
    if os.name == "posix":
        assert out.stat().st_mode & 0o077 == 0
    assert subprocess.run([*cmd, out], cwd=folder, capture_output=True).returncode == 2
    assert out.read_bytes() == original
    moved = folder/"unpacked-model"
    with ZipFile(out) as z:
        assert set(z.namelist()) == {"my-network/"+n for n in (*result["files"], ".gitignore", "report.json")}
        assert z.read("my-network/.gitignore") == b"*\n"
        z.extractall(moved)
    assert run("verify", moved/"my-network", "--expect", head) == result
    rejected = folder/"invalid.zip"
    for name in ("model.bnet", "train.py", "report.json"):
        path = project/name
        good = path.read_bytes()
        path.write_bytes(good[:-1]+bytes([good[-1] ^ 1]))
        failure = subprocess.run([*cmd, rejected], cwd=folder, capture_output=True)
        assert failure.returncode == 2 and b"trusted report" in failure.stderr and not rejected.exists()
        path.write_bytes(good)
    print("Transferred only the pinned project, preserved the destination and rejected changed files")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="boros-skill-") as tmp:
        test(Path(tmp))
        offline(Path(tmp))
