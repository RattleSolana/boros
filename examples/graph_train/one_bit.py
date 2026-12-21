#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check a proposed Transformer result using only the last training request and claim."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

if __name__ == "__main__" and not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import boros as b
from boros import safetensors as st
from boros_run.records import read, require, unique_write
from examples.sequence import reverse as seq


def pack(tensor):
    return struct.pack(f"<{tensor.numel()}d", *tensor.flatten().tolist())


def audit(request, candidate, expected):
    """The verifier has no reference model, final weight hash, or edit location."""
    require(sha256(request).hexdigest() == expected, "different training assignment")
    require(len(request) >= 18 and request[:4] in (b"GTR1", b"GTR2"), "invalid graph training header")
    steps = struct.unpack_from("<H", request, 6)[0]
    parameters = list(seq.Reverse().named_parameters())
    tensors = st.load_file(candidate)

    def take(key, shape):
        require(key in tensors and tensors[key].shape == shape, f"expected {key} of shape {shape}")
        return pack(tensors.pop(key))

    claim = bytearray(take("losses", (steps,)))
    for name, p in parameters:
        for key in ("model", "exp_avg", "exp_avg_sq"):
            claim.extend(take(f"{key}.{name}", p.shape))
    require(not tensors, "unexpected extra tensors")
    proposed = b.GraphRun(request, bytes(claim))
    diff = proposed.difference()
    if diff is None:
        return None
    report = asdict(diff)
    if diff.parameter is not None:
        name, p = parameters[diff.parameter]
        coord, index = [], diff.element
        for size in reversed(p.shape):
            index, axis = divmod(index, size)
            coord.append(axis)
        report.update(name=name, index=coord[::-1])
    report["bits"] = [8*diff.byte+i for i in range(8) if diff.xor & (1 << i)]
    return report


def generate(file):
    """Autoregressive decoding. Neither the target nor the other model is an input."""
    model = seq.Reverse().eval()
    data = st.load_file(file)
    model.load_state_dict({k[6:]: v for k, v in data.items() if k.startswith("model.")})
    rows = seq.sequences()[seq.TRAIN+seq.VALID:]
    answers, logits = [], []
    with b.no_grad():
        for start in range(0, len(rows), seq.BATCH):
            prompts = [x + [seq.SEP] for x in rows[start:start+seq.BATCH]]
            for _ in range(seq.LENGTH):
                values = model(b.tensor(prompts))[:, -1]
                digits = values.argmax(-1).tolist()
                for prompt, digit in zip(prompts, digits, strict=True):
                    prompt.append(int(digit))
                logits.extend(values.tolist())
            answers.extend(p[seq.LENGTH+1:] for p in prompts)
    text = "".join("".join(map(str, x))+" "+"".join(map(str, y))+"\n"
                   for x, y in zip(rows, answers, strict=True))
    return text.encode("ascii"), logits


def challenge(out, model, opt, run):
    # Two ordinary SafeTensors files. The headers, loss log and all optimizer
    # buffers stay identical. The first output weight changes sign.
    data = {"losses": b.tensor(run.losses)}
    state = opt.state
    for name, p in model.named_parameters():
        data[f"model.{name}"] = p
        for key in ("exp_avg", "exp_avg_sq"):
            data[f"{key}.{name}"] = state[p][key]
    clean, edited = out/"clean.safetensors", out/"edited.safetensors"
    st.save_file(data, clean)
    original = clean.read_bytes()
    start = 8 + struct.unpack_from("<Q", original)[0]
    header = json.loads(original[8:start])
    pos = start + header["model.head.weight"]["data_offsets"][0]
    changed = bytearray(original)
    changed[pos+7] ^= 128
    unique_write(edited, changed)
    require(sum((a ^ z).bit_count() for a, z in zip(original, changed, strict=True)) == 1,
            "expected a single flipped bit")
    require(audit(run.request, clean, run.request_sha256) is None, "original claim failed replay")
    finding = audit(run.request, edited, run.request_sha256)
    require(finding is not None and finding["name"] == "head.weight" and finding["field"] == "value"
            and finding["index"] == [0, 0] and finding["bits"] == [63], "unexpected replay result")

    before, a = generate(clean)
    after, z = generate(edited)
    gold = json.loads(Path(seq.__file__).with_name("evidence.json").read_text())
    require(sha256(before).hexdigest() == gold["predictions_sha256"] and before == after,
            "the generated digits changed")
    changes = [abs(x-y) for u, v in zip(a, z, strict=True) for x, y in zip(u, v, strict=True)]
    unique_write(out/"last.gtr", run.request)
    report = {
        "weight_before": struct.unpack_from("<d", original, pos)[0],
        "weight_after": struct.unpack_from("<d", changed, pos)[0],
        "changed_weight_bits": 1, "file_byte": pos+7, "file_bytes": len(changed),
        "original_sha256": sha256(original).hexdigest(), "edited_sha256": sha256(changed).hexdigest(),
        "request_sha256": run.request_sha256, "replayed_steps": len(run.losses),
        "claim_bytes": len(run.result), "first_difference": finding,
        "logits": len(changes), "changed_logits": sum(d > 0 for d in changes),
        "max_absolute_logit_change": max(changes), "unchanged_digits": len(a),
        "exact_sequences": gold["sequences_correct"], "predictions_sha256": sha256(after).hexdigest(),
    }
    print(f"{report['changed_logits']} changed logits, {len(a)} identical digits, {finding}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--expect", required=True, help="independent SHA-256 of the training request")
    args = parser.parse_args()
    mismatch = audit(read(args.request, 512 << 20), args.candidate, args.expect)
    print("Exact replay" if mismatch is None else json.dumps(mismatch, sort_keys=True))
    sys.exit(int(mismatch is not None))
