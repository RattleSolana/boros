#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise the four wide verdicts independently of the Python model and packet writer."""

from argparse import ArgumentParser
import math
from pathlib import Path
import struct
import subprocess

from proof import sample


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def check(root):
    rejections = 0

    def run(name, packet, reject=False):
        nonlocal rejections
        binary = root / name if root else Path("bazel-bin/examples") / name / name
        result = subprocess.run([binary], input=packet, capture_output=True, timeout=30)
        if result.stderr or result.returncode != int(reject) or (reject and result.stdout):
            raise AssertionError((name, len(packet), result.returncode, result.stderr[:200]))
        rejections += reject
        return result.stdout

    for n in [2, 64, 65, 256, 4096]:
        m = 257
        start = pack("4s4BHH", b"DPR2", 1, 0, 4, 0, 1, m)
        refs = pack("H", n-1)*m
        layer = pack("HH", 1, n) + bytes(8*(2*n-1)) + pack("d", 1)
        rest = layer + bytes(8*m)
        assert run("dense_predict", start + refs + rest) == refs + pack("H", m)
        assert run("dense_predict", start + bytes(2*m) + rest) == refs + pack("H", 0)
        run("dense_predict", start + pack("H", n) + refs[2:] + rest, True)
        # Signed zeros tie. The earliest index wins.
        ties = pack("HH", 1, n) + pack("d", -0.0) * (2*n) + bytes(8*m)
        assert run("dense_predict", start + refs + ties) == bytes(2*m+2)

    start = pack("4s4BHH", b"DPR2", 1, 0, 2, 0, 1, 1)
    layer = pack("HH5d", 1, 2, 0, 0, 1000, -1000, 1)
    assert struct.unpack("<dd", run("dense_predict", start+layer)) == (0.0, -2000.0)
    # Exhaust the packed feature alphabet and compare every division to explicit f64.
    start = pack("4s4BHH", b"DPR2", 1, 0, 0, 1, 1, 256)
    layer = pack("HH2d", 1, 1, 1, 0)
    raw = pack("256d", *(i/255 for i in range(256)))
    assert run("dense_predict", start + layer + bytes(range(256))) == raw
    assert run("dense_predict", start[:7]+b"\0"+start[8:] + layer + raw) == raw

    # A zero logit pair has probabilities (1/2, 1/2). The derivative is
    # (-1/2, 1/2) for class zero and has this same value for weight and bias.
    start = pack("4s4B4H", b"DTR2", 1, 2, 1, 1, 1, 2, 1, 1)
    layer = pack("HH", 1, 2) + bytes(8*12)
    row = pack("B2d", 255, 1, 0)
    update = pack("H8dH", 1, 0.25, 1, 0.5, 0.75, 0.5, 0, 0.5, 0.25, 0)
    packet = start + layer + row + update
    state = pack("6d", 0.125, -0.125, -0.25, 0.25, 0.0625, 0.0625)*2
    assert run("dense_net", packet) == state
    for offset in range(0, len(state), 8):
        claim = bytearray(state)
        claim[offset] ^= 1
        suffix = pack("I", len(claim)) + claim + packet
        run("dense_verify", b"DVR2" + suffix, True)
        mask = bytes(offset) + b"\1" + bytes(len(claim)-offset-1)
        assert run("dense_diff", b"DIF2" + suffix) == mask
    assert run("dense_verify", b"DVR2" + pack("I", len(state)) + state + packet) == b""
    # Unselected rows are still part of the table and must be well-formed.
    two = start[:14] + pack("H", 2) + layer
    assert run("dense_net", two + row*2 + update) == state
    run("dense_net", two + row + pack("B2d", 0, math.nan, 0) + update, True)
    plain = two[:7] + b"\0" + two[8:]
    raw = pack("3d", 1, 1, 0)
    assert run("dense_net", plain + raw*2 + update) == state
    run("dense_net", plain + raw + pack("3d", math.inf, 1, 0) + update, True)
    # Multiple references to one sample gather the same payload in order.
    twice = pack("H", 2) + update[2:] + pack("H", 0)
    first_only = run("dense_net", start + layer + row + twice)
    assert run("dense_net", two + row + pack("B2d", 7, 0, 1) + twice) == first_only
    # Momentum updates include the incoming slot on the next step.
    first = sample("examples/dense_net")
    second = first[:20] + run("dense_net", first) + first[52:]
    v = 0.9*(-4.0)-2.0
    assert run("dense_net", second) == pack("4d", 1.5-0.125*v, v, 0.5-0.125*v, v)

    for name in ["dense_net", "dense_predict", "dense_verify", "dense_diff"]:
        raw = sample("examples/" + name)
        for i in range(len(raw)):
            run(name, raw[:i], True)
        for bad in (b"?" + raw[1:], raw + b"\0", raw[:4] + b"\xff"*4 + raw[8:]):
            run(name, bad, True)
    for offset, value in ((4, 0), (4, 65), (5, 3), (6, 2), (7, 2), (8, 0), (10, 0),
                          (12, 0), (14, 0), (16, 0), (18, 0), (-2, 1)):
        run("dense_net", packet[:offset]+bytes([value])+packet[offset+1:], True)
    for offset, value in ((20, math.inf), (52, -1), (len(start+layer)+1, math.nan),
                          (len(packet)-66, -0.01), (len(packet)-58, 0), (len(packet)-50, 1),
                          (len(packet)-42, 1), (len(packet)-34, 0), (len(packet)-26, -0.1),
                          (len(packet)-18, 0), (len(packet)-10, math.nan)):
        run("dense_net", packet[:offset]+pack("d", value)+packet[offset+8:], True)
    print("Wide logits, stable logs, all byte values, momentum, Adam, labels up to 4096 passed")
    print(f"Rejected {rejections} invalid requests and checked every field's one-bit mask")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verified", type=Path, help="flat directory of checked executables")
    check(parser.parse_args().verified)
