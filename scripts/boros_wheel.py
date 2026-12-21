#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Small offline PEP 517 backend for the reviewed x86-64 Linux runtime."""

import argparse
import base64
import hashlib
import io
import os
from pathlib import Path
import runpy
import sys
import tomllib
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
VERSION = runpy.run_path(str(ROOT / "boros/_version.py"))["__version__"]
DIST = PROJECT["name"].replace("-", "_") + "-" + VERSION
INFO = DIST + ".dist-info"
TAG = "py3-none-linux_x86_64"


def metadata():
    lines = [
        "Metadata-Version: 2.4",
        f"Name: {PROJECT['name']}",
        f"Version: {VERSION}",
        f"Summary: {PROJECT['description']}",
        f"Requires-Python: {PROJECT['requires-python']}",
        f"License-Expression: {PROJECT['license']}",
    ]
    for path in PROJECT["license-files"]:
        lines.append(f"License-File: {path}")
    for name, url in PROJECT["urls"].items():
        lines.append(f"Project-URL: {name}, {url}")
    for extra, requirements in PROJECT["optional-dependencies"].items():
        lines.append(f"Provides-Extra: {extra}")
        for requirement in requirements:
            lines.append(f'Requires-Dist: {requirement} ; extra == "{extra}"')
    return ("\n".join(lines) + "\n\nRequires x86-64 Linux with AVX2.\n").encode()


def contents(directory):
    packager = runpy.run_path(str(ROOT / "scripts/package-runtime.py"))
    try:
        checked = packager["programs"](directory)
    except FileNotFoundError as exc:
        raise ValueError("runtime unavailable, first run sh scripts/build-runtime.sh "
                         '"$RATTLE" or set BOROS_BIN_DIR to a verified runtime') from exc
    files = {}
    for name, data, executable in packager["payload"](checked):
        if name in PROJECT["license-files"]:
            name = INFO + "/licenses/" + name
        elif not name.startswith(("boros/", "boros_run/")):
            name = "boros_run/_data/" + name
        if name in files:
            raise ValueError(f"duplicate wheel entry {name}")
        files[name] = (data, executable)
    files["boros_run/_data/__init__.py"] = (b"", False)
    scripts = "[console_scripts]\n" + "".join(
        f"{name} = {fn}\n" for name, fn in PROJECT["scripts"].items())
    wheel = ("Wheel-Version: 1.0\nGenerator: boros_wheel\nRoot-Is-Purelib: false\n"
             f"Tag: {TAG}\n")
    files[f"{INFO}/METADATA"] = (metadata(), False)
    files[f"{INFO}/WHEEL"] = (wheel.encode(), False)
    files[f"{INFO}/entry_points.txt"] = (scripts.encode(), False)
    return files


def entry(name, executable):
    # Fixed timestamps, file modes, entry order and storage without compression
    # keep the wheel reproducible across machines, time zones and zlib versions.
    info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = (0o100755 if executable else 0o100644) << 16
    return info


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise ValueError("build the CPU wheel on x86-64 Linux")
    directory = os.environ.get("BOROS_BIN_DIR")
    files = contents(Path(directory) if directory else None)
    record = []
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as wheel:
        for name in sorted(files, key=lambda key: (key.startswith(INFO + "/"), key)):
            if not name.isascii() or any(c in name for c in ',\r\n"'):
                raise ValueError("unsupported wheel file name")
            data, executable = files[name]
            wheel.writestr(entry(name, executable), data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            record.append(f"{name},sha256={digest.decode()},{len(data)}\n")
        path = f"{INFO}/RECORD"
        record.append(f"{path},,\n")
        wheel.writestr(entry(path, False), "".join(record).encode())
    name = f"{DIST}-{TAG}.whl"
    destination = Path(wheel_directory)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / name).open("xb") as out:
        out.write(buffer.getbuffer())
    return name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="output directory, existing wheels are preserved")
    parser.add_argument("--verified", type=Path, help="flat verified executables from scripts/check.sh")
    args = parser.parse_args()
    if args.verified:
        os.environ["BOROS_BIN_DIR"] = str(args.verified.resolve(strict=True))
    try:
        filename = build_wheel(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.output / filename)
