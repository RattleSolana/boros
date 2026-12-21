#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the graph session's wire protocol, numerical parity and lifetime."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import _graph, _session, runtime


def frame(data):
    return struct.pack("<Q", len(data)) + data


def leaf(value=3., flags=1):
    return struct.pack("<4sH4B4Hd", b"GRF1", 1, 0, 0, 0, flags, 0, 0, 1, 1, value)


def train():
    b.manual_seed(813)
    net = b.nn.Sequential(b.nn.Linear(3, 5), b.nn.ReLU(), b.nn.Linear(5, 2))
    opt = b.optim.AdamW(net.parameters(), lr=.05)
    x, y = b.randn(7, 3), b.randn(7, 2)
    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss = (net(x)-y).square().mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.safetensors"
        b.save_checkpoint(path, net, opt)
        return losses, path.read_bytes()


class Framing(TestCase):
    def test_threads(self):
        self.assertEqual(b.get_num_threads(), 1)
        for value in (False, True, 0, 1., 3, "2"):
            with self.assertRaisesRegex(ValueError, "threads"), b.session(threads=value):
                self.fail("invalid thread budget")
        with b.session(threads=2):
            with b.session(), b.session(threads=2):
                self.assertEqual(b.get_num_threads(), 2)
                self.assertEqual(_graph.invoke(leaf(), 8), struct.pack("<d", 3.))
                child = _session.active().child
            with self.assertRaisesRegex(ValueError, "nested"), b.session(threads=1):
                self.fail("conflicting nested thread budgets")
            self.assertIs(_session.active().child, child)
            self.assertEqual(b.get_num_threads(), 2)
        self.assertEqual(b.get_num_threads(), 1)

    def test_parallel_wire(self):
        binary = runtime.executable("graph_session")
        prefix = frame(b"PAR2"+leaf()) + frame(leaf(-0.)) + frame(b"PAR2"+leaf(flags=0))
        output = frame(struct.pack("<d", 3.)) + frame(struct.pack("<d", -0.)) + frame(b"")
        for payload, status in [(b"", 0), (b"PAR2", 1), (b"PAR1"+leaf(), 1),
                                (b"PAR2PAR2"+leaf(), 1), (b"PAR2"+leaf()+b"x", 1)]:
            result = subprocess.run([binary], input=prefix+frame(payload), capture_output=True, timeout=5)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (status, output, b""))

    def test_parallel_products(self):
        b.manual_seed(641)
        for m, k, n in ((3, 1, 2), (257, 256, 129), (384, 512, 256), (511, 383, 513)):
            x, y, seed = b.randn(m, k), b.randn(k, n), b.randn(m, n)

            def compute(x=x, y=y, seed=seed):
                left = x.detach().requires_grad_()
                right = y.detach().requires_grad_()
                out = left @ right
                out.backward(seed)
                return tuple(t._node.read() for t in (out, left.grad, right.grad))

            serial = compute()
            with b.session(threads=2):
                self.assertEqual(compute(), serial)
                self.assertEqual(compute(), serial)

    def test_cross_mode_replay(self):
        b.manual_seed(81)
        x, y = b.randn(256, 384), b.randn(256, 256)

        def train_model(repeat, verify=None):
            w = b.nn.Parameter(b.zeros(384, 256))
            optimizer = b.optim.AdamW([w], lr=.001)
            loss = (x @ w - y).square().mean()
            steps = loss if repeat else [loss, loss]
            run = optimizer.run(steps, repeat=2 if repeat else None, verify=verify)
            return run, w._node.read()

        for repeat in (True, False):
            serial, weight = train_model(repeat)
            with b.session(threads=2):
                threaded = train_model(repeat)
                self.assertEqual(threaded, (serial, weight))
                self.assertEqual(train_model(repeat, verify=serial), threaded)
                altered = bytes([serial.result[0] ^ 4]) + serial.result[1:]
                self.assertEqual(serial.difference(altered).xor, 4)
            self.assertTrue(threaded[0].verify())
            self.assertEqual(train_model(repeat, verify=threaded[0]), threaded)

    def test_protocol(self):
        path = runtime.executable("graph_session")
        valid = frame(leaf()) + frame(leaf(flags=0)) + frame(leaf(-0.))
        output = frame(struct.pack("<d", 3.)) + frame(b"") + frame(struct.pack("<d", -0.))
        stop = bytes(8)
        for suffix, status in [
            (stop, 0), (frame(b"GRF1"), 1), (frame(leaf()+b"x"), 1),
            (struct.pack("<Q", (512 << 20)+1), 1), (b"\xff"*8, 1),
            *((frame(leaf())[:n], 2) for n in range(len(frame(leaf())))),
        ]:
            result = subprocess.run([path], input=valid+suffix, capture_output=True, timeout=5)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (status, output, b""))

    def test_training_and_replay_frames(self):
        path = runtime.executable("graph_session")
        p = b.nn.Parameter(3.)
        opt = b.optim.SGD([p], lr=.25)
        run = opt.run(p*p, repeat=2)
        claim = run.result[:-1] + bytes([run.result[-1] ^ 128])
        diff = struct.pack("<4sI", b"DGT1", len(claim)) + claim + run.request
        prefix = frame(leaf()) + frame(run.request) + frame(diff) + frame(leaf(flags=0))
        output = (frame(struct.pack("<d", 3.)) + frame(run.result)
                  + frame(bytes(len(claim)-1) + bytes([128])) + frame(b""))
        for invalid in (b"DGT1", diff[:-1], diff + bytes(1), run.request[:-1],
                        b"GTR1" + run.request[4:], b"GTR3" + run.request[4:]):
            result = subprocess.run([path], input=prefix + frame(invalid) + frame(leaf()) + bytes(8),
                                    capture_output=True, timeout=5)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (1, output, b""))

    def test_one_worker_for_mixed_training(self):
        def schedule():
            p = b.nn.Parameter(3.)
            opt = b.optim.AdamW([p], lr=.01)
            opt.zero_grad()
            (p*p).backward()
            opt.step()
            first = opt.run([p*p, p*p + .5], max_grad_norm=.1)
            second = opt.run(p*p, repeat=3)
            for run in (first, second):
                self.assertTrue(run.verify(request_sha256=run.request_sha256))
                claim = bytes([run.result[0] ^ 1]) + run.result[1:]
                self.assertEqual(run.difference(claim).step, 1)
            return first, second, (p*p).item()

        expected = schedule()
        with patch.object(runtime, "executable", wraps=runtime.executable) as lookup, b.session():
            self.assertEqual(schedule(), expected)
            lookup.assert_called_once_with("graph_session")
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "replay.bgraph"
                head = expected[1].save(path)
                self.assertEqual(b.GraphRun.load(path, expect=head), expected[1])
            lookup.assert_called_once_with("graph_session")

    def test_rejected_run_is_atomic(self):
        p = b.nn.Parameter(3.)
        opt = b.optim.SGD([p], lr=.25, momentum=.5)
        with b.session():
            p.grad = b.tensor(7.)
            with self.assertRaisesRegex(ValueError, "rejected"):
                opt.run([p*p, p/0])
            self.assertEqual((p.item(), p.grad.item()), (3., 7.))
            self.assertFalse(opt.state)
            self.assertIsNone(_session.active().child)
            accepted = opt.run(p*p, repeat=1)
            self.assertEqual(accepted.losses, (9.,))
            self.assertEqual(p.item(), 1.5)
            self.assertTrue(accepted.verify())

    def test_mixed_outputs(self):
        with b.session():
            for size in (0, 1, 4095, 4096, 4097, 131072):
                if not size:
                    self.assertEqual(_graph.invoke(leaf(flags=0), 0), b"")
                    continue
                rows, cols = (1, size) if size <= 4096 else ((17, 241) if size == 4097 else (32, 4096))
                self.assertEqual(rows*cols, size)
                x = b.full((rows, cols), 3., requires_grad=True)
                y = x.square()
                y.backward(b.ones_like(y))
                self.assertEqual(y._node.read(), struct.pack("<d", 9.)*size)
                self.assertEqual(x.grad._node.read(), struct.pack("<d", 6.)*size)

    def test_failure_does_not_publish(self):
        p = b.tensor(2., requires_grad=True)
        p.grad = b.tensor(11.)
        with b.session():
            self.assertEqual((p*2).item(), 4.)
            first = _session.active().child
            with self.assertRaisesRegex(ValueError, "rejected"):
                (p/0).backward()
            self.assertEqual(first.returncode, 1)
            self.assertEqual(p.grad.item(), 11.)
            p.square().backward()
            self.assertEqual(p.grad.item(), 15.)
            self.assertIsNot(first, _session.active().child)
            with self.assertRaisesRegex(ValueError, "response length"):
                _graph.invoke(leaf(), 7)
            self.assertIsNone(_session.active().child)
            self.assertEqual(_graph.invoke(leaf(), 8), struct.pack("<d", 3.))

    def test_bad_worker(self):
        # Stand-ins cover failures that a successfully checked worker cannot produce.
        spawn = subprocess.Popen
        prefix = "import os,time,struct; os.read(0,34); "
        for body, message in [
            ("os.write(1, b'x'*4)", "incomplete"),
            ("os.write(1, struct.pack('<Q',8)+b'x'*4)", "incomplete"),
            ("os.write(1, b'\\xff'*8)", "response length"),
            ("os.write(2,b'x'); os.write(1, struct.pack('<Q',8)+b'x'*8)", "diagnostics"),
            ("time.sleep(2)", "exceeded"),
        ]:
            cmd = [sys.executable, "-I", "-B", "-c", prefix+body]
            with (
                b.session(), patch.object(_session, "_TIMEOUT", .5),
                patch.object(subprocess, "Popen", side_effect=lambda _, cmd=cmd, **kw: spawn(cmd, **kw)),
                self.assertRaisesRegex(ValueError, message),
            ):
                _graph.invoke(leaf(), 8)


class Lifetime(TestCase):
    def test_equivalence(self):
        isolated = train()
        with b.session():
            self.assertEqual(train(), isolated)

    def test_scope(self):
        before = len(os.listdir("/proc/self/fd"))
        with patch.object(runtime, "executable", wraps=runtime.executable) as pin:
            with b.session():
                pin.assert_not_called()
                self.assertEqual((b.tensor(1.)+1).item(), 2.)
                child = _session.active().child
                with b.session():
                    for i in range(500):
                        self.assertEqual((b.tensor(i)+1).item(), i+1)
                    self.assertIs(_session.active().child, child)
                stale = copy_context()
            self.assertIsNone(stale.run(_session.active))
            self.assertEqual(child.returncode, 0)
            pin.assert_called_once_with("graph_session")
        with self.assertRaisesRegex(RuntimeError, "cancel"), b.session():
            (b.tensor(3.)+2).item()
            child = _session.active().child
            raise RuntimeError("cancel")
        self.assertIsNotNone(child.returncode)
        self.assertEqual(len(os.listdir("/proc/self/fd")), before)

    def test_concurrent(self):
        def task(i):
            self.assertIsNone(_session.active())
            with b.session():
                return [(b.tensor(i)*j).item() for j in range(15)]

        with b.session(), ThreadPoolExecutor(max_workers=4) as pool:
            parent = _session.active()
            (b.tensor(3.)+2).item()
            jobs = [pool.submit(copy_context().run, task, i) for i in range(8)]
            for i, job in enumerate(jobs):
                self.assertEqual(job.result(), [i*j for j in range(15)])
            self.assertIs(parent, _session.active())
            self.assertEqual((b.tensor(7.)+2).item(), 9.)

    def test_fork(self):
        with b.session():
            self.assertEqual((b.tensor(3.)+2).item(), 5.)
            original = _session.active()
            pid = os.fork()
            if not pid:
                try:
                    if _session.active() is None:
                        with b.session():
                            ok = (b.tensor(7.)+2).item() == 9.
                        os._exit(int(not ok))
                finally:
                    os._exit(2)
            self.assertEqual(os.waitpid(pid, 0), (pid, 0))
            self.assertEqual((b.tensor(3.)+3).item(), 6.)
            self.assertIs(original, _session.active())


if __name__ == "__main__":
    main()
