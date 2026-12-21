#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Closed training, differential replay and failure atomicity without PyTorch."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boros as b
from boros import nn, optim, runtime
from boros.nn import functional as F
from boros_run.records import digest
from proof import output, sample


def toggle(data, offset, mask=1):
    copy = bytearray(data)
    copy[offset] ^= mask
    return bytes(copy)


def task(start=3., lr=.25):
    p = b.tensor(start, requires_grad=True)
    return p, optim.SGD([p], lr=lr)


def snapshot(opt):
    return [(p._node.read(), opt._states.get(p)) for p in opt._params]


class Raw(TestCase):
    def test_packet(self):
        request = sample("examples/graph_train")
        result = output("examples/graph_train")
        exe = runtime.executable("graph_train")
        self.assertEqual(runtime.invoke(exe, request), result)
        claim = bytearray(result)
        claim[0] ^= 0x11
        claim[-1] ^= 0x80
        reported = struct.pack("<4sI", b"DGT1", len(result)) + claim + request
        self.assertEqual(runtime.invoke(exe, reported), b"\x11"+bytes(22)+b"\x80")

        # Every truncated training prefix, a truncated or extra replay byte,
        # malformed headers, a missing dependency, invalid shapes and rules.
        bad = [request[:end] for end in range(len(request))]
        bad.extend((request+b"\0", reported[:-1], reported+b"\0", reported[:7],
                    toggle(reported, 4), toggle(reported, 1)))
        for offset, xor in ((0, 1), (4, 1), (6, 2), (8, 3), (9, 1), (18, 1), (20, 1),
                            (30, 1), (32, 255), (33, 2), (34, 2), (38, 3), (42, 1),
                            (44, 1), (53, 128), (113, 1), (122, 1), (133, 128)):
            bad.append(toggle(request, offset, xor))
        # Replacing the loss by a constant disconnects the parameter. Supplying
        # its gradient instead, or appending one after the rule, is also invalid.
        bad.extend((request[:32] + struct.pack("<BB4Hd", 0, 0, 0, 0, 1, 1, 42.) + request[42:],
                    request[:42] + struct.pack("<d", 6.) + request[42:],
                    request + struct.pack("<d", 3.),
                    request[:10] + struct.pack("<d", -2.) + request[18:],
                    request[:10] + struct.pack("<d", float("nan")) + request[18:],
                    request[:22] + struct.pack("<d", float("nan")) + request[30:]))
        for i, packet in enumerate(bad):
            run = subprocess.run([exe], input=packet, capture_output=True, timeout=5)
            self.assertEqual((run.returncode, run.stdout, run.stderr), (1, b"", b""), i)
        print(f"Rejected {len(bad)} malformed training or replay requests", flush=True)

    def test_compact_packet(self):
        # Derive a compact two-step trace from the independently specified
        # scalar GTR1 fixture. Both ordinary graphs and both rules are equal.
        full = sample("examples/graph_train")
        frame = full[30:42]
        rule = full[42:110]
        self.assertEqual(full[110:], frame + rule)
        request = b"GTR2" + full[4:30] + rule*2 + frame
        result = output("examples/graph_train")
        exe = runtime.executable("graph_train")
        self.assertEqual(runtime.invoke(exe, request), result)
        # A different learning rate in the second rule must be applied.
        changed = bytearray(request)
        struct.pack_into("<d", changed, 30+68+4, .125)
        self.assertEqual(struct.unpack("<3d", runtime.invoke(exe, bytes(changed))), (9., 2.25, 1.125))
        p, opt = task()
        run = opt.run(p*p, repeat=2)
        self.assertEqual((run.request, run.result), (request, result))
        self.assertEqual(run.difference(toggle(run.result, 13)).step, 2)
        self.assertEqual(run.difference(toggle(run.result, 23)).field, "value")

        bad = [request[:i] for i in range(len(request))]
        bad.extend((request + b"\0", request + frame, request[:30] + rule + frame,
                    request[:30] + frame + rule*2, request[:30] + rule*2 + b"\0\0",
                    b"GTR3" + request[4:], b"GTR1" + request[4:],
                    b"GTR2" + full[4:], toggle(request, 9), toggle(request, 30),
                    toggle(request, 98), toggle(request, 6, 2)))
        for i, packet in enumerate(bad):
            process = subprocess.run([exe], input=packet, capture_output=True, timeout=5)
            self.assertEqual((process.returncode, process.stdout, process.stderr), (1, b"", b""), i)
        print(f"Rejected {len(bad)} malformed shared-graph schedules", flush=True)


class Closed(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "job.bgraph"
        b.manual_seed(72)

    def test_exact_schedule(self):
        p, opt = task()
        p.grad = b.tensor(1e9)
        first = p*p
        run = opt.run([first, first])
        self.assertEqual(run.request, sample("examples/graph_train"))
        self.assertEqual(run.result, output("examples/graph_train"))
        self.assertEqual(run.losses, (9., 2.25))
        self.assertEqual(p.item(), .75)
        self.assertIsNone(p.grad)
        self.assertTrue(run.verify(request_sha256=digest(run.request)))
        self.assertIsNone(run.difference())
        with self.assertRaises(RuntimeError):
            first.backward()
        with self.assertRaisesRegex(ValueError, "expected SHA"):
            run.verify(request_sha256="00"*32)
        self.assertEqual(run.difference(toggle(run.result, 13)).step, 2)
        self.assertEqual(run.difference(toggle(run.result, 23)).field, "value")

    def test_repeated_graph(self):
        for config in (optim.SGD(.07), optim.SGD(.03, .8), optim.Adam(), optim.AdamW(.004)):
            for limit in (None, 0., .05):
                model = nn.Linear(5, 3)
                other = nn.Linear(5, 3)
                other.load_state_dict(model.state_dict())
                opt = config.bind(model.parameters())
                old = config.bind(other.parameters())
                x = b.randn(20, 5)
                y = b.randn(20, 3)
                for count in (1, 7):
                    trace = opt.run(F.mse_loss(model(x), y), repeat=count, max_grad_norm=limit)
                    legacy = old.run([F.mse_loss(other(x), y)]*count, max_grad_norm=limit)
                    self.assertEqual(trace.request[:4], b"GTR2")
                    self.assertEqual(legacy.request[:4], b"GTR1")
                    self.assertEqual(trace.result, legacy.result)
                    self.assertEqual(snapshot(opt), snapshot(old))
                    self.assertTrue(trace.verify())
                    if count > 1:
                        self.assertLess(len(trace.request), len(legacy.request)//2)

    def test_repeated_groups_and_resume(self):
        def train(model):
            return optim.AdamW([
                {"params": [model.weight], "betas": (.75, .93)},
                {"params": [model.bias], "lr": .005, "weight_decay": 0.}
            ], lr=.01, weight_decay=.1)

        model = nn.Linear(3, 2)
        other = nn.Linear(3, 2)
        old, compact = train(other), train(model)
        other.load_state_dict(model.state_dict())
        x = b.randn(8, 3)
        for steps in (3, 5):
            trace = compact.run(model(x).square().mean(), repeat=steps, max_grad_norm=.8)
            legacy = old.run([other(x).square().mean()]*steps, max_grad_norm=.8)
            self.assertEqual(legacy.result, trace.result)
            self.assertEqual(snapshot(old), snapshot(compact))
            path = self.path.with_name(f"update-{steps}.safetensors")
            head = b.save_checkpoint(path, model, compact)
            model = nn.Linear(3, 2)
            compact = train(model)
            b.load_checkpoint(path, model, compact, expect=head)
            self.assertEqual(snapshot(old), snapshot(compact))

    def test_repeated_assignment(self):
        p, opt = task()
        trace = opt.run(p*p, repeat=6)
        head = trace.save(self.path)
        verified = b.GraphRun.load(self.path, expect=head, request_sha256=trace.request_sha256)
        q, other = task()
        start = snapshot(other)
        for count in (0, -1, 1., True, 65536, 5):
            with self.assertRaises(ValueError):
                other.run(q*q, repeat=count, verify=verified)
            self.assertEqual(snapshot(other), start)
        with self.assertRaises(ValueError):
            other.run([q*q], repeat=6)
        with self.assertRaises(ValueError):
            other.run(q+q, repeat=6, verify=verified)
        self.assertEqual(snapshot(other), start)
        self.assertEqual(other.run(q*q, repeat=6, verify=verified), trace)
        self.assertEqual(snapshot(other), snapshot(opt))

    def test_eager_agreement(self):
        for config in (optim.SGD(.07), optim.SGD(.03, .8), optim.Adam(), optim.AdamW(.004)):
            def net():
                return nn.Sequential(nn.Linear(2, 7), nn.Tanh(), nn.Linear(7, 3))

            model, eager = net(), net()
            eager.load_state_dict(model.state_dict())
            fast = config.bind(model.parameters())
            slow = config.bind(eager.parameters())
            for size in (2, 9):
                losses, expected = [], []
                for i in range(size):
                    x = b.randn(4+i, 2)
                    y = [j % 3 for j in range(4+i)]
                    losses.append(F.cross_entropy(model(x), y))
                    slow.zero_grad()
                    value = F.cross_entropy(eager(x), y)
                    value.backward()
                    expected.append(value.item())
                    slow.step()
                run = fast.run(iter(losses))
                self.assertEqual(run.losses, tuple(expected))
                self.assertEqual(snapshot(fast), snapshot(slow))
                self.assertTrue(run.verify())

    def test_clamp_rechecks_bounds(self):
        for slope in (2., -2.):
            p, opt = task(start=.5, lr=1.)
            run = opt.run([slope * p.clamp(0, 1)] * 3)
            limit = 0. if slope > 0 else slope
            self.assertEqual(run.losses, (.5*slope, limit, limit))
            self.assertEqual(p.item(), .5-slope)
            self.assertTrue(run.verify())

    def test_clipping(self):
        for config in (optim.SGD(.03), optim.SGD(.02, .8), optim.Adam(), optim.AdamW(.004)):
            a = nn.Linear(4, 2)
            c = nn.Linear(4, 2)
            c.load_state_dict(a.state_dict())
            fast, slow = config.bind(a.parameters()), config.bind(c.parameters())
            x = b.randn(8, 4)
            for limit in (0., 1.e-4, .25, 1.e8):
                run = fast.run([a(x).square().sum()]*3, max_grad_norm=limit)
                for loss in run.losses:
                    slow.zero_grad()
                    y = c(x).square().sum()
                    y.backward()
                    nn.utils.clip_grad_norm_(c.parameters(), limit)
                    slow.step()
                    self.assertEqual(loss, y.item())
                self.assertEqual(snapshot(fast), snapshot(slow))
                self.assertTrue(run.verify())
            for invalid in (True, -1., float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    fast.run(a(x).sum(), max_grad_norm=invalid)

    def test_first_difference(self):
        p, q = nn.Parameter([2., 4.]), nn.Parameter([3., 5.])
        opt = optim.AdamW([p, q])
        run = opt.run((q*p + q.square()).sum())
        names = ["value", "exp_avg", "exp_avg_sq"]
        for i in range(6):
            at = 8 + 16*i + 11
            changed = toggle(run.result, at, 0x20)
            diff = run.difference(changed)
            self.assertEqual((diff.parameter, diff.field, diff.element, diff.byte, diff.xor),
                             (i//3, names[i % 3], 1, 3, 0x20))
            with self.assertRaisesRegex(ValueError, "replay differs"):
                replace(run, result=changed).verify()
        with self.assertRaises(ValueError):
            run.delta(run.result[1:])

    def test_receiver(self):
        p, sender = task()
        run = sender.run([p*p]*4)
        head = run.save(self.path)
        with self.assertRaises(FileExistsError):
            run.save(self.path)
        loaded = b.GraphRun.load(self.path, expect=head)
        for start, rate in ((4, .25), (3, .125)):
            q, receiver = task(start, rate)
            before = snapshot(receiver)
            with self.assertRaisesRegex(ValueError, "assignment"):
                receiver.run([q*q]*4, verify=loaded)
            self.assertEqual(snapshot(receiver), before)
        q, receiver = task()
        with self.assertRaisesRegex(ValueError, "replay differs"):
            receiver.run([q*q]*4, verify=replace(loaded, result=toggle(loaded.result, -1)))
        self.assertEqual(q.item(), 3.)
        self.assertFalse(receiver.state)
        self.assertEqual(loaded, receiver.run([q*q]*4, verify=loaded))
        self.assertEqual(snapshot(receiver), snapshot(sender))
        raw = self.path.read_bytes()
        for damaged in (b"", raw[1:], raw[:-1], raw+b"\0", toggle(raw, -1), toggle(raw, 6)):
            self.path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                b.GraphRun.load(self.path)

    def test_shared_embedding(self):
        p = nn.Embedding(6, 4)
        q = nn.Embedding(6, 4)
        q.load_state_dict(p.state_dict())
        a, c = optim.Adam(p.parameters()), optim.Adam(q.parameters())

        def loss(layer, i):
            x = layer([0, 3, 3, i])
            return (x @ x.T).square().mean()

        run = a.run(loss(p, i) for i in range(6))
        for i in range(6):
            c.zero_grad()
            ordinary = loss(q, i)
            ordinary.backward()
            self.assertEqual(run.losses[i], ordinary.item())
            c.step()
        self.assertEqual(snapshot(a), snapshot(c))

    def test_live_padding(self):
        p, q = (nn.Embedding(3, 1, padding_idx=0) for _ in range(2))
        p.load_state_dict({"weight": b.tensor([[2.], [3.], [4.]])})
        q.load_state_dict(p.state_dict())
        rule = optim.AdamW(lr=.25, weight_decay=1.)
        fast, eager = rule.bind(p.parameters()), rule.bind(q.parameters())
        run = fast.run([p([0, 1]).sum()] * 3)
        for loss in run.losses:
            eager.zero_grad()
            value = q([0, 1]).sum()
            value.backward()
            self.assertEqual(q.weight.grad.tolist(), [[0.], [1.], [0.]])
            self.assertEqual(loss, value.item())
            eager.step()
        self.assertEqual(snapshot(fast), snapshot(eager))
        self.assertTrue(run.verify())

    def test_shared_padding_row(self):
        table = nn.Embedding(2, 1, padding_idx=0)
        table.load_state_dict({"weight": b.tensor([[2.], [3.]])})
        opt = optim.SGD(table.parameters(), lr=.25)
        # A second use updates the row. Only that use contributes a gradient.
        loss = table([0, 0]).sum() + table.weight[0].square().sum()
        run = opt.run([loss] * 3)
        self.assertEqual(run.losses, (8., 3., 1.25))
        self.assertEqual(table.weight.tolist(), [[.25], [3.]])
        self.assertTrue(run.verify())

    def test_compact_slices_and_legacy_assignment(self):
        def job(verify=None):
            p = nn.Parameter(b.arange(32).reshape(1, 1, 32))
            rule = optim.SGD([p], lr=.02, momentum=.9)
            x = p.expand(5, 3, 32)[:, :, 4:20]
            loss = x.sum(dim=(0, 1)).square().mean()
            return rule.run([loss, loss, loss], verify=verify)

        with patch("boros._layout.row_window", return_value=None):
            legacy = job()
        current = job()
        self.assertLess(len(current.request), len(legacy.request)//2)
        self.assertEqual(current.result, legacy.result)
        self.assertEqual(job(current), current)
        self.assertEqual(job(legacy), legacy)
        changed = b.GraphRun(toggle(legacy.request, 23), legacy.result)
        with self.assertRaisesRegex(ValueError, "assignment differs"):
            job(changed)

    def test_large_assignment_payloads(self):
        def job(*, verify=None, repeat=None, fill=1.):
            p = nn.Parameter(.25)
            rule = optim.SGD([p], lr=.01, momentum=.9)
            # A 16 KiB input precedes a 4 KiB legacy index map in every step.
            x = b.full((64, 32), fill)
            loss = (x[:, 1:17] * p).square().mean()
            return rule.run([loss]*3 if repeat is None else loss, repeat=repeat, verify=verify)

        with patch("boros._layout.row_window", return_value=None):
            legacy = job()
        current, repeated = job(), job(repeat=3)
        self.assertEqual(current.result, legacy.result)
        self.assertEqual(current.result, repeated.result)
        self.assertEqual(legacy, job(verify=legacy))
        self.assertEqual(current, job(verify=current))
        self.assertEqual(repeated, job(verify=repeated, repeat=3))
        with self.assertRaisesRegex(ValueError, "assignment differs"):
            job(verify=legacy, fill=2.)

    def test_column_operations_and_legacy_assignment(self):
        def job(verify=None):
            p = nn.Parameter(b.arange(5).reshape(1, 5, 1))
            scalar = nn.Parameter(.5)
            rule = optim.AdamW([p, scalar], lr=.01)
            x = p.expand(1, 5, 62) * scalar
            loss = (x.sum(-1).square() + x.mean(-1)).mean()
            return rule.run([loss, loss, loss], verify=verify)

        def explicit(x, shape, steps, base=0, *, reduce=False):
            from boros._layout import offsets
            dims = x.shape if reduce else shape
            return x._route(shape, offsets(dims, steps, base), reduce=reduce)

        with patch("boros.tensor.Tensor._strided", explicit):
            legacy = job()
        current = job()
        self.assertLess(len(current.request), len(legacy.request)//2)
        self.assertEqual(current.result, legacy.result)
        self.assertEqual(job(current), current)
        self.assertEqual(job(legacy), legacy)
        changed = b.GraphRun(toggle(legacy.request, 250), legacy.result)
        with self.assertRaisesRegex(ValueError, "assignment differs"):
            job(changed)

    def test_no_partial_publish(self):
        p, q = nn.Parameter(2.), nn.Parameter(4.)
        rule = optim.AdamW([p, q])
        rule.run(p*q)
        before = snapshot(rule)
        foreign = nn.Parameter(1.)
        for losses in ([], [p], [p*q, p*2], [p*foreign], [p*q, p*q/b.tensor(0.)],
                       [p*q, (p*q).expand(2)], [p*q, q.detach()]):
            with self.assertRaises(ValueError):
                rule.run(losses)
            self.assertEqual(snapshot(rule), before)
        with patch("boros.runtime.invoke", return_value=bytes(8)), self.assertRaises(ValueError):
            rule.run(p*q)
        self.assertEqual(snapshot(rule), before)
        old = p*q
        rule.run(p*q)
        with self.assertRaises(RuntimeError):
            rule.run(old)
        q_was = snapshot(rule)[1]
        rule.run(p.square())
        self.assertEqual(snapshot(rule)[1], q_was)

    @skipUnless(find_spec("cryptography"), "install cryptography to test Ed25519 signatures")
    def test_signed(self):
        from boros_run.signing import generate

        p, opt = task()
        run = opt.run(p*p)
        key, other = self.path.parent/"key", self.path.parent/"other"
        generate(key)
        generate(other)
        head = run.save(self.path, sign_with=key)
        owner = key/"public.hex"
        signed = b.GraphRun.load(self.path, expect=head, owner=owner)
        self.assertEqual(run, signed)
        with self.assertRaises(ValueError):
            signed.save(self.path.parent/"unsigned")
        for args in ({}, {"expect": head}, {"owner": owner}, {"owner": owner, "expect": "11"*32},
                     {"owner": other/"public.hex", "expect": head}):
            with self.assertRaises(ValueError):
                b.GraphRun.load(self.path, **args)
        # A valid signer can still sign a numerically wrong answer.
        second = self.path.parent/"wrong"
        wrong = replace(run, result=toggle(run.result, -1))
        head = wrong.save(second, sign_with=key)
        with self.assertRaisesRegex(ValueError, "replay differs"):
            b.GraphRun.load(second, expect=head, owner=owner)


if __name__ == "__main__":
    main()
