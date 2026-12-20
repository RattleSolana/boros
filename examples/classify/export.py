#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export the known 120-epoch digit demo as a self-contained offline HTML file."""

import argparse
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import sys

MODEL = "106a4b1d3334ce559b1f8cb2345d3bcae81428569ce0af3e7f8bac6222c690d5"
TEST = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"
MARKER = "<!-- Boros demo bundle -->"


def payload(path, length, digest):
    with path.open("rb") as stream:
        data = stream.read(length + 1)
    if len(data) != length or sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name} differs from the published 120-epoch demo")
    # The Base64 alphabet contains no HTML tag or attribute delimiters.
    return b64encode(data).decode("ascii")


def export(directory, output):
    model = payload(directory / "digits.bin", 38512, MODEL)
    rows = payload(directory / "test.csv", 264712, TEST)
    viewer = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    if viewer.count(MARKER) != 1:
        raise ValueError("expected one demo marker in viewer.html")
    # All markup and filenames are fixed. Only the checked byte strings vary.
    bundle = f"""<p id="bundle" data-model="{model}" data-rows="{rows}">
    E. Alpaydin &amp; C. Kaynak (1998).
    <a href="https://doi.org/10.24432/C50P49" rel="noreferrer">Optical Recognition of Handwritten Digits</a>.
    UCI Machine Learning Repository,
    <a href="https://creativecommons.org/licenses/by/4.0/" rel="noreferrer">CC BY 4.0</a>.
    The bundled test file is unchanged. The model was trained on the separate training split.
  </p>"""
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(viewer.replace(MARKER, bundle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path, help="output directory from demo.py")
    parser.add_argument("output", type=Path, help="new standalone .html file")
    args = parser.parse_args()
    try:
        export(args.demo, args.output)
    except (OSError, ValueError) as exc:
        sys.exit(f"export failed: {exc}")
    print(f"Open {args.output} locally. It includes the model and all 1,797 test images.")


if __name__ == "__main__":
    main()
