"""Build unproved x86 test programs through the project's shared build gate."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(repo, output, name, source, mode="baseline", *, typed=False):
    script = "build-typed.sh" if typed else "build-crate.sh"
    subprocess.run(
        [
            "sh",
            str(ROOT / "scripts" / script),
            str(repo),
            str(output),
            mode,
            name,
            str(source),
        ],
        check=True,
    )
