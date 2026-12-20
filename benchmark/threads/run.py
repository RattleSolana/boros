#!/usr/bin/env python3
"""Build and measure the proof-enabled output-block benchmark on x86-64 Linux."""

import argparse
import datetime
import json
import os
import platform
import subprocess
from pathlib import Path

from validate import (
    BINARY, FIELDS, ROOT, TARGET, manifest, method, plan, references, report, require,
    sha, summarize, validate,
)


def build(rattle, output_base):
    # Build here to avoid accidentally timing a stale binary or an unproved copy.
    env = dict(os.environ, BOROS_STRICT_TOOLCHAIN="1")
    subprocess.run(["sh", "scripts/link-rattle.sh", rattle], cwd=ROOT, check=True, env=env)
    command = ["bazel", "--ignore_all_rc_files", "--batch"]
    if output_base:
        command.append(f"--output_base={output_base.resolve()}")
    command.extend(["build", "--jobs=1", "--lockfile_mode=error", TARGET])
    subprocess.run(command, cwd=ROOT, check=True, env=env)
    return verify_binary()


def verify_binary():
    payload = BINARY.read_bytes()
    verdict = BINARY.with_suffix(".verdict").read_bytes()
    require(payload and payload == verdict, "Executable is missing or differs from the verdict")
    require(not BINARY.with_suffix(".verdict.axioms").exists(), "Unexpected axiom list")
    return sha(payload), sha(verdict)


def topology(cpu):
    base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    freq = base / "cpufreq/cpuinfo_max_freq"
    return {
        "cpu": cpu,
        "package": int((base / "topology/physical_package_id").read_text()),
        "core": int((base / "topology/core_id").read_text()),
        "max_khz": int(freq.read_text()) if freq.exists() else 0,
    }


def host(allowed):
    # Prefer two cores of the same speed and socket. Never pair SMT siblings.
    choices = sorted(map(topology, allowed), key=lambda c: (-c["max_khz"], c["cpu"]))
    first = choices[0]
    others = [
        c for c in choices
        if (c["package"], c["core"]) != (first["package"], first["core"])
    ]
    require(others, "Two distinct physical cores must be available in process affinity")
    second = min(others, key=lambda c: (c["package"] != first["package"], -c["max_khz"]))
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    model = next(line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))
    return {
        "system": platform.system(),
        "kernel": platform.release(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "processor": model,
        "allowed_cpu_count": len(allowed),
        "cpus": [first, second],
    }


def measure(expected, cpus):
    trials = []
    original = os.sched_getaffinity(0)
    try:
        for trial in plan():
            r, count, m, k, n, steps, mode = trial
            selected = {cpu["cpu"] for cpu in cpus[:count]}
            os.sched_setaffinity(0, selected)
            require(os.sched_getaffinity(0) == selected, "Failed to set process affinity")
            args = [str(v) for v in (mode, m, k, n, steps)]
            data = subprocess.check_output([BINARY, *args], timeout=30)
            line, raw = data.split(b"\n", 1)
            fields = line.decode("ascii").split()
            require(fields[:-2] == args, "Driver reported a different workload")
            runs, ns = map(int, fields[-2:])
            require(raw == expected[m, k, n, steps, mode], f"Wrong output in round {r}, {args}")
            trials.append([*trial, runs, ns, sha(raw)])
    finally:
        os.sched_setaffinity(0, original)
    return trials


def save(path, record):
    # One line per observation makes raw runs diffable without a huge nested file.
    summary = {k: v for k, v in record.items() if k != "trials"}
    raw = ",\n".join("    " + json.dumps(row) for row in record["trials"])
    content = json.dumps(summary, indent=2)[:-2] + ',\n  "trials": [\n' + raw + "\n  ]\n}\n"
    require(json.loads(content) == record, "Record failed to round-trip")
    with path.open("x") as stream:
        stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle", type=Path, help="Root of the pinned Rattle checkout")
    parser.add_argument("output", type=Path, help="A new JSON result file")
    parser.add_argument("--output-base", type=Path, help="Optional Bazel output directory")
    args = parser.parse_args()
    require(not args.output.exists(), "Choose an unused output path")
    sources = manifest()
    system = host(os.sched_getaffinity(0))
    binary, verdict = build(args.rattle.resolve(), args.output_base)
    expected = references()
    start = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    trials = measure(expected, system["cpus"])
    require(verify_binary() == (binary, verdict), "Executable changed while timing")
    record = {
        "schema": 1, "started_utc": start,
        "host": system, "method": method(), "source_sha256": sources,
        "binary_sha256": binary, "verdict_sha256": verdict,
        "fields": FIELDS, "trials": trials, "summary": summarize(trials),
    }
    validate(record, expected)
    save(args.output, record)
    report(record["summary"])


if __name__ == "__main__":
    main()
