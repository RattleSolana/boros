#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the Boros starter. Fetch only pinned source if the skill was copied alone."""

from hashlib import sha256
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

REVISION = "627dd1e595e41fc7451193cb3499c106f9b46fb1"
SOURCE_SHA256 = "b96288d5de35e086523f69f565ead8e7e3a201ef0669478e9ee24d550fa8f859"
URL = f"https://codeload.github.com/RattleSolana/boros/zip/{REVISION}"


def selected(name):
    return (name in ("LICENSE", "NOTICE") or name.endswith("/verdict.sha256")
            or (name.endswith(".py") and name.split("/")[0] in ("boros", "boros_run", "verify")))


def unpack(raw, root):
    """Check a manifest for the selected source files before writing or importing any."""
    prefix = "boros-" + REVISION + "/"
    contents = {}
    total = 0
    with ZipFile(io.BytesIO(raw)) as archive:
        for entry in archive.infolist():
            name = entry.filename.removeprefix(prefix)
            if not selected(name):
                continue
            total += entry.file_size
            if (not entry.filename.startswith(prefix) or name in contents or total > 4 << 20
                    or any(not part or part in (".", "..") for part in name.split("/"))
                    or "\\" in name or ":" in name):
                raise ValueError("invalid Boros source archive")
            contents[name] = archive.read(entry)
    manifest = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(contents.items()))
    if sha256(manifest.encode()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Boros source differs from the skill pin")
    for name, data in contents.items():
        dest = root/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)


def run():
    from boros.project import entrypoint
    entrypoint()


def main():
    if not sys.flags.isolated or sys.version_info < (3, 11):
        sys.exit("Use Python 3.11 or newer with -I to run the Boros skill.")
    # Only use a project installation from the selected interpreter. Never
    # import Python files from the caller's data directory.
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version("boros-rattle")
    except PackageNotFoundError:
        installed = None
    if installed == "0.2.0a21":
        return run()
    with TemporaryDirectory(prefix="boros-starter-") as folder:
        try:
            with urlopen(URL, timeout=30) as response:
                raw = response.read((8 << 20) + 1)
            if len(raw) > 8 << 20:
                raise ValueError("unexpected source size")
            unpack(raw, Path(folder))
        except (OSError, ValueError, BadZipFile) as exc:
            sys.exit(f"Could not load pinned Boros source ({exc}). Use a trusted checkout offline.")
        sys.path.insert(0, folder)
        run()


if __name__ == "__main__":
    main()
