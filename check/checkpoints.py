#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strict tensor-file and custom checkpoint tests. Signatures are optional."""

from importlib.util import find_spec
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boros as b
from boros import nn, optim, safetensors as st
from boros_run.records import decode_record, digest, encode


def raw(header, payload):
    h = header.encode("utf-8") if isinstance(header, str) else json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(h)) + h + payload


def entry(**kwargs):
    return {"dtype": "F64", "shape": [1], "data_offsets": [0, 8], **kwargs}


def model(p=.25):
    net = nn.Sequential(nn.Linear(3, 7), nn.LayerNorm(7), nn.SiLU(), nn.Dropout(p), nn.Linear(7, 2))
    net.register_buffer("scale", b.tensor(1.))
    return net


def step(net, rule):
    x = b.tensor([[-1., 0., 1.], [.5, .25, -.5], [.3, -.4, -.7]])
    rule.zero_grad()
    loss = nn.CrossEntropyLoss()(net(x) * net.scale, [1, 0, 1])
    loss.backward()
    rule.step()
    return loss.item()


def snapshot(net, opt):
    return [(v._node.read(), opt._states.get(v)) for v in net.parameters()]


class Files(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        b.manual_seed(871)

    def test_data_only(self):
        path = self.root/"model.safetensors"
        params = {"weight": b.tensor([[1., 2., -0.]]), "μ": b.tensor(1.5), "b": b.tensor([3.])}
        head = st.save_file(params, path, metadata={"where": "sample"})
        restored = st.load_file(path, expect=head)
        for k, v in params.items():
            self.assertEqual(restored[k].shape, v.shape)
            self.assertEqual(restored[k]._node.read(), v._node.read())
        with self.assertRaises(FileExistsError):
            st.save_file(params, path)
        with self.assertRaises(ValueError):
            st.load_file(path, expect="00"*32)
        with self.assertRaises(ValueError):
            st.save_file({"__metadata__": b.ones(2)}, self.root/"reserved")
        with self.assertRaises(ValueError):
            st.save_file(params, self.root/"meta", {"x": 1})
        net = model()
        first = self.root/"weights"
        head = st.save_model(net, first)
        new = model()
        st.load_model(new, first, expect=head)
        self.assertEqual([p.tolist() for p in net.parameters()], [p.tolist() for p in new.parameters()])

    def test_malformed(self):
        valid = st._serialize({"x": b.tensor(1.)})
        for end in range(len(valid)):
            with self.assertRaises(ValueError):
                st._deserialize(valid[:end])
        for blob in (
            valid+b"x", raw({"x": entry(), "y": entry()}, bytes(16)),
            raw('{"x": {}, "x": ' + json.dumps(entry()) + "}", bytes(8)),
            raw({"__metadata__": {"a": True}, "x": entry()}, bytes(8)),
            raw({"x": entry()}, struct.pack("<d", math.nan)),
            raw({"x": entry()}, struct.pack("<d", math.inf)),
            raw({"x": entry()}, struct.pack("<d", 2.0**501)),
            raw({"x": entry(data_offsets=[1, 9])}, bytes(9)),
            raw({"x": entry(data_offsets=[False, 8])}, bytes(8)),
            raw({"x": entry(shape=[True])}, bytes(8)),
            raw({"x": entry(shape=[0])}, bytes(8)),
            raw({"x": entry(shape=[4097])}, bytes(8)),
            raw({"x": entry(shape=[2])}, bytes(8)),
            raw({"x": entry(dtype="U64")}, bytes(8)),
            raw({"x": entry(extra=True)}, bytes(8)),
            raw({"x": entry(dtype="F32")}, bytes(8)),
            raw({"x": entry(dtype="F32", data_offsets=[0, 4])}, struct.pack("<f", math.nan)),
        ):
            with self.assertRaises(ValueError):
                st._deserialize(blob)

    def test_continuation(self):
        for i, settings in enumerate((optim.SGD(.03), optim.SGD(.03, .75),
                                      optim.Adam(.01), optim.AdamW(.01))):
            net = model()
            net[0].bias.requires_grad_(False)
            net[1].eval()
            net.scale.copy_(b.tensor(.75))
            rule = settings.bind(net.parameters())
            for _ in range(4):
                step(net, rule)
            b.randn(1)  # leaves a cached second draw
            path = self.root/f"{i}.safetensors"
            head = b.save_checkpoint(path, net, rule, metadata={"step": "4"})
            expected = [step(net, rule) for _ in range(3)]
            noise = b.randn(11).tolist()
            restored = model()
            again = type(settings)(restored.parameters())
            self.assertEqual(b.load_checkpoint(path, restored, again, expect=head), {"step": "4"})
            self.assertEqual(restored.scale.item(), .75)
            self.assertFalse(restored[0].bias.requires_grad)
            self.assertFalse(restored[1].training)
            self.assertTrue(restored[3].training)
            self.assertEqual([step(restored, again) for _ in range(3)], expected)
            self.assertEqual(snapshot(net, rule), snapshot(restored, again))
            self.assertEqual(b.randn(11).tolist(), noise)

    def test_no_partial_restore(self):
        net = model()
        rule = optim.Adam(net.parameters())
        step(net, rule)
        p = self.root/"first"
        b.save_checkpoint(p, net, rule)
        tensors, meta = st._deserialize(p.read_bytes())
        receiver = model()
        other = optim.Adam(receiver.parameters())
        step(receiver, other)
        before = snapshot(receiver, other)
        for i, key in enumerate(("model.0.weight", "optimizer.0.exp_avg", "optimizer.0.exp_avg_sq")):
            edited = dict(tensors)
            edited[key] = tensors[key] + 0.125
            changed = self.root/f"bad-{i}"
            st.save_file(edited, changed, meta)
            with self.assertRaisesRegex(ValueError, "tensor data differs"):
                b.load_checkpoint(changed, receiver, other)
            self.assertEqual(snapshot(receiver, other), before)
        for i, which in enumerate(("words", "steps", "optimizer", "parameters")):
            record = decode_record(meta["boros_training"].encode())
            if which == "words":
                record["body"]["random"]["words"][-1] = 65536
            elif which == "steps":
                record["body"]["steps"][-1] = 0
            elif which == "optimizer":
                record["body"]["optimizer"]["eps"] = "00"*8
            else:
                record["body"]["parameters"].reverse()
            changed = self.root/f"invalid-{i}"
            st.save_file(tensors, changed, {"boros_training": encode(record).decode()})
            with self.assertRaises(ValueError):
                b.load_checkpoint(changed, receiver, other)
            self.assertEqual(snapshot(receiver, other), before)
        wrong = model(.3)
        with self.assertRaisesRegex(ValueError, "structure"):
            b.load_checkpoint(p, wrong, optim.Adam(wrong.parameters()))
        with self.assertRaisesRegex(ValueError, "order"):
            b.load_checkpoint(p, receiver, optim.Adam(reversed(list(receiver.parameters()))))
        with self.assertRaisesRegex(ValueError, "type mismatch"):
            b.load_checkpoint(p, receiver, optim.AdamW(receiver.parameters()))

    @skipUnless(find_spec("cryptography"), "install signing extra")
    def test_signed(self):
        from boros_run.signing import generate

        first, second = self.root/"first", self.root/"second"
        key, fake = self.root/"key", self.root/"fake"
        generate(key)
        generate(fake)
        owner = key/"public.hex"
        net = model()
        rule = optim.AdamW(net.parameters())
        step(net, rule)
        old = b.save_checkpoint(first, net, rule, sign_with=key)
        next_loss = step(net, rule)
        new = b.save_checkpoint(second, net, rule, sign_with=key)
        out = model()
        other = optim.AdamW(out.parameters())
        for kwargs in ({}, {"expect": old}, {"owner": owner}, {"expect": new, "owner": owner},
                       {"expect": old, "owner": fake/"public.hex"}):
            with self.assertRaises(ValueError):
                b.load_checkpoint(first, out, other, **kwargs)

        tensors, meta = st._deserialize(first.read_bytes())
        record = decode_record(meta["boros_training"].encode())
        record["body"]["steps"][0] += 1
        changed = self.root/"edited"
        st.save_file(tensors, changed, {"boros_training": encode(record).decode()})
        with self.assertRaisesRegex(ValueError, "signature"):
            b.load_checkpoint(changed, out, other, expect=digest(changed.read_bytes()), owner=owner)

        b.load_checkpoint(first, out, other, expect=old, owner=owner)
        self.assertEqual(next_loss, step(out, other))
        self.assertEqual(snapshot(net, rule), snapshot(out, other))
        with self.assertRaises(ValueError):
            b.save_checkpoint(self.root/"unsigned", out, other)
        self.assertEqual(new, b.save_checkpoint(self.root/"resumed", out, other, sign_with=key))


if __name__ == "__main__":
    main()
