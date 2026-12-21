#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an offline, source-only Boros skill for agents that accept a ZIP."""

import argparse
from hashlib import sha256
import io
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".agents/skills/boros"
ENTRY = b"""# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys

if not sys.flags.isolated or sys.version_info < (3, 11):
    sys.exit("Use Python 3.11 or newer with -I to run the Boros skill.")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from boros.project import entrypoint
entrypoint()
"""


def build():
    sys.path.insert(0, str(ROOT))
    from boros import _bundle

    # Expand the project's allowlisted runner so all code can be inspected.
    # No nested archives, fetch logic, local training data or native programs.
    files = {name: (SKILL/name).read_bytes() for name in ("SKILL.md", "agents/openai.yaml", "scripts/export.py")}
    files["scripts/start.py"] = ENTRY
    with ZipFile(io.BytesIO(_bundle.build())) as source:
        for name in source.namelist():
            if name != "__main__.py":
                files["scripts/" + name] = source.read(name)

    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for name, content in sorted(files.items()):
            info = ZipInfo("boros/" + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    return data.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("dist/boros.zip"))
    dest = parser.parse_args().output
    payload = build()
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with dest.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        parser.error("choose a new output file")
    print(f"{sha256(payload).hexdigest()}  {dest}")
