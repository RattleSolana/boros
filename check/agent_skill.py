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


if __name__ == "__main__":
    with TemporaryDirectory(prefix="boros-skill-") as tmp:
        test(Path(tmp))
