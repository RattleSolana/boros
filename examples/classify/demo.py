#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the Rattle classifier and run the official UCI Optdigits train/test split."""

import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
# Alpaydin & Kaynak (1998), UCI, CC BY 4.0. https://doi.org/10.24432/C50P49
URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
FILES = (
    ("optdigits.tra", "train.csv", "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"),
    ("optdigits.tes", "test.csv", "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"),
)
ARCHIVE = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"


def dataset(archive):
    print("Loading UCI Optdigits (Alpaydin & Kaynak, CC BY 4.0)", flush=True)
    source = archive.open("rb") if archive else urllib.request.urlopen(URL, timeout=60)
    with source as stream:
        raw = stream.read(1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("unexpected UCI archive digest")
    result = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for member, name, digest in FILES:
            data = z.read(member)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"unexpected {member} digest")
            result[name] = data
    return result


def preview(binary, model, out):
    rows = (out / "test.csv").read_text().splitlines()[:4]
    sample = out / "pixels.csv"
    sample.write_text("".join(row.rsplit(",", 1)[0] + "\n" for row in rows))
    guesses = subprocess.check_output([binary, "predict", model, sample], text=True).splitlines()
    print("\nFirst four held-out images")
    images = [list(map(int, row.split(",")[:-1])) for row in rows]
    for i in range(0, 64, 8):
        print("  ".join("".join(" .:+#"[p // 4] * 2 for p in a[i:i + 8]) for a in images))
    print("  ".join(f"   predicted {g}  " for g in guesses))
    print("  ".join(f"   actual    {row.rsplit(',', 1)[1]}  " for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle", type=Path, help="pinned Rattle checkout")
    parser.add_argument("output", type=Path, help="new directory to keep model, CLI and CSVs")
    parser.add_argument("--archive", type=Path, help="use a local copy of the pinned UCI ZIP")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error("the output directory must be new")
    files = dataset(args.archive)
    out.mkdir(mode=0o700)
    for name, data in files.items():
        (out / name).write_bytes(data)
    binary = out / "classify"
    model = out / "digits.bin"
    subprocess.run(["sh", HERE / "build.sh", args.rattle, binary], check=True)
    print("Training 64 → ReLU(64) → 10 in Rattle", flush=True)
    subprocess.run([binary, "train", out / "train.csv", "120", model], check=True)
    result = subprocess.check_output([binary, "evaluate", model, out / "test.csv"], text=True)
    metrics = dict(line.split() for line in result.splitlines())
    print(f"Held out    {metrics['correct']}/{metrics['examples']} ({float(metrics['accuracy']):.2%})")
    print(f"Checkpoint  {model}")
    print(f"SHA-256     {hashlib.sha256(model.read_bytes()).hexdigest()}")
    preview(binary, model, out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"digit demo failed: {exc}")
