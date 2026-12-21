#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Learning rates, transactional scheduler restores and exact scheduled training."""

import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boros as b
from boros import lr_scheduler as lr, nn, optim
from boros.optim.lr_scheduler import StepLR


def optimizer(rate=.5):
    return optim.SGD([nn.Parameter(2.)], lr=rate)


def warmup(opt):
    warm = lr.LinearLR(opt, start_factor=.25, total_iters=3)
    decay = lr.CosineAnnealingLR(opt, T_max=2, eta_min=.001)
    return lr.SequentialLR(opt, [warm, decay], milestones=[3])


class Schedules(TestCase):
    def test_public_api(self):
        self.assertIs(StepLR, optim.lr_scheduler.StepLR)
        self.assertIs(lr, optim.lr_scheduler)
        opt = optimizer()
        group = opt.state_dict()["param_groups"]
        s = StepLR(opt, step_size=2, gamma=.25)
        self.assertIsInstance(s, lr.LRScheduler)
        self.assertEqual(opt.state_dict()["param_groups"], group)
        s.get_last_lr()[0] = 1.
        s.base_lrs[0] = 1.
        self.assertEqual((s.last_epoch, s.get_last_lr(), s.base_lrs), (0, [.5], [.5]))
        opt.lr = .25
        s.step()
        self.assertEqual(opt.lr, .25)
        s.step()
        self.assertEqual(opt.lr, .0625)
        s.step(2)
        self.assertEqual(opt.lr, .125)

    def test_initial_and_boundary_rates(self):
        opt = optimizer()
        s = lr.MultiStepLR(opt, iter([2, 0, 2]), gamma=.5)
        self.assertEqual(opt.lr, .25)
        s.state_dict()["milestones"].clear()
        s.step()
        s.step()
        self.assertEqual(opt.lr, .0625)
        s.step(0)
        self.assertEqual(opt.lr, .25)
        opt = optimizer()
        s = warmup(opt)
        rates = []
        for _ in range(6):
            rates.append(opt.lr)
            s.step()
        self.assertEqual(rates[:4], [.125, .25, .375, .5])
        self.assertAlmostEqual(rates[4], .2505)
        self.assertEqual(rates[5], .001)
        self.assertGreater(opt.lr, .001)
        opt = optimizer()
        s = lr.LinearLR(opt, end_factor=0.)
        for _ in range(6):
            s.step()
        self.assertEqual(opt.lr, 0.)

    def test_plateau(self):
        opt = optimizer()
        s = lr.ReduceLROnPlateau(opt, mode="max", factor=.5, threshold=.25, patience=1,
                                 threshold_mode="abs", cooldown=2, min_lr=[.15], eps=.01)
        s.load_state_dict(json.loads(json.dumps(s.state_dict(), allow_nan=False)))
        for metric, best, bad, cooldown, rate in [
            (1., 1., 0, 0, .5), (1., 1., 1, 0, .5), (1.25, 1., 0, 2, .25),
            (1.5, 1.5, 0, 1, .25), (1., 1.5, 0, 0, .25), (1., 1.5, 1, 0, .25),
            (1., 1.5, 0, 2, .15),
        ]:
            s.step(b.tensor(metric))
            self.assertEqual((s.best, s.num_bad_epochs, s.cooldown_counter, opt.lr),
                             (best, bad, cooldown, rate))
        for _ in range(5):
            s.step(0)
        self.assertEqual(opt.lr, .15)
        s = lr.ReduceLROnPlateau(opt, factor=.5, patience=0, eps=.1, cooldown=1)
        s.step(1)
        s.step(1)
        self.assertTrue(s.in_cooldown)
        self.assertEqual(opt.lr, .15)

    def test_invalid_settings(self):
        opt = optimizer()
        for make, kwargs in (
            (StepLR, dict(step_size=True)), (StepLR, dict(step_size=0)),
            (lr.ExponentialLR, dict(gamma=math.inf)), (lr.ExponentialLR, dict(gamma=-1)),
            (lr.MultiStepLR, dict(milestones=[1, False])), (lr.MultiStepLR, dict(milestones=[-1])),
            (lr.ConstantLR, dict(total_iters=0)), (lr.ConstantLR, dict(factor=0)),
            (lr.LinearLR, dict(start_factor=0)), (lr.LinearLR, dict(end_factor=math.nan)),
            (lr.CosineAnnealingLR, dict(T_max=0)), (lr.CosineAnnealingLR, dict(T_max=1, eta_min=-.1)),
            (lr.ReduceLROnPlateau, dict(patience=-1)), (lr.ReduceLROnPlateau, dict(mode="up")),
            (lr.ReduceLROnPlateau, dict(factor=1)), (lr.ReduceLROnPlateau, dict(min_lr=[.1, .2])),
        ):
            with self.subTest(make=make, options=kwargs), self.assertRaises(ValueError):
                make(opt, **kwargs)
            self.assertEqual(opt.lr, .5)
        with self.assertRaises(ValueError):
            StepLR(optim.SGD(.2), 1)
        a, c = StepLR(opt, 3), StepLR(opt, 2)
        for phases, milestones in (([a, a], [3]), ([a, c], [0]), ([a, c], []),
                                   ([a, StepLR(optimizer(), 3)], [2]),
                                   ([a, lr.ReduceLROnPlateau(opt)], [2])):
            with self.assertRaises(ValueError):
                lr.SequentialLR(opt, phases, milestones)
        self.assertEqual((a.last_epoch, c.last_epoch, opt.lr), (0, 0, .5))

    def test_failed_step(self):
        opt = optimizer(2.0**200)
        s = lr.ExponentialLR(opt, 2.)
        before = s.state_dict()
        for args in ((), (-1,), (True,), (1.5,), (4000,)):
            with self.assertRaises(ValueError):
                s.step(*args)
            self.assertEqual(s.state_dict(), before)
            self.assertEqual(opt.lr, 2.0**200)
        s = lr.ReduceLROnPlateau(opt, patience=0)
        s.step(2)
        before = s.state_dict()
        for metric in (True, math.nan, math.inf, None, "1", b.ones(2)):
            with self.assertRaises(ValueError):
                s.step(metric)
            self.assertEqual(s.state_dict(), before)
            self.assertEqual(opt.lr, 2.0**200)

    def assert_rejected(self, schedule, **changes):
        before = schedule.state_dict()
        rate = schedule.optimizer.lr
        with self.subTest(changes=changes), self.assertRaises(ValueError):
            schedule.load_state_dict(dict(before, **changes))
        self.assertEqual(schedule.state_dict(), before)
        self.assertEqual(schedule.optimizer.lr, rate)

    def test_load_validates_before_commit(self):
        opt = optimizer()
        s = lr.MultiStepLR(opt, [1, 2], gamma=.5)
        s.step()
        for field, value in (("name", "StepLR"), ("optimizer", 1), ("gamma", math.nan),
                             ("milestones", [-1]), ("milestones", "1"), ("base_lrs", [.1, .2]),
                             ("last_epoch", True), ("_last_lr", [math.inf]), ("_last_lr", [-1])):
            self.assert_rejected(s, **{field: value})
        with self.assertRaises(ValueError):
            s.load_state_dict({})
        record = s.state_dict()
        clone = lr.MultiStepLR(optimizer(), [])
        clone.load_state_dict(record)
        record["milestones"].clear()
        self.assertEqual(s.state_dict(), clone.state_dict())
        plateau = lr.ReduceLROnPlateau(opt, patience=2, cooldown=2)
        plateau.step(.5)
        for changes in (dict(num_bad_epochs=3), dict(cooldown_counter=-1), dict(mode="minimum"),
                        dict(num_bad_epochs=1, cooldown_counter=1), dict(best=math.inf), dict(best=None)):
            self.assert_rejected(plateau, **changes)
        seq = warmup(optimizer())
        seq.step()
        for changes in (dict(T_max=0), dict(last_epoch=2), dict(base_lrs=[.8])):
            children = seq.state_dict()["_schedulers"]
            children[0]["start_factor"] = .9
            children[1].update(changes)
            self.assert_rejected(seq, _schedulers=children)
        self.assert_rejected(seq, _milestones=[])
        self.assert_rejected(seq, _last_lr=[0.])

    def test_closure(self):
        for factory in (optim.SGD, optim.Adam, optim.AdamW):
            p, q = nn.Parameter(2.), nn.Parameter(2.)
            opt, ordinary = factory([p]), factory([q])
            calls = []

            def closure():
                self.assertTrue(b.is_grad_enabled())
                opt.zero_grad()
                loss = p.square()
                calls.append(loss)
                loss.backward()
                return loss

            with b.no_grad():
                self.assertIs(opt.step(closure), calls[0])
                self.assertFalse(b.is_grad_enabled())
            self.assertEqual(len(calls), 1)
            q.square().backward()
            self.assertIsNone(ordinary.step())
            self.assertEqual((p.item(), opt._states[p]), (q.item(), ordinary._states[q]))
            opt.zero_grad()
            self.assertEqual(opt.step(lambda: 7), 7)
            with self.assertRaises(ZeroDivisionError):
                opt.step(lambda: 1/0)
            self.assertEqual((p.item(), opt._states[p]), (q.item(), ordinary._states[q]))

    def test_exact_checkpoint_and_graph_replay(self):
        def build():
            net = nn.Linear(2, 1)
            opt = optim.AdamW(net.parameters(), lr=.04)
            return net, opt, warmup(opt)

        x = b.tensor([[.5, -1.], [.3, .125]])
        net, opt, schedule = build()
        opt.run([net(x).square().mean()] * 2)
        schedule.step()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.safetensors"
            head = b.save_checkpoint(path, net, opt, metadata={
                "scheduler": json.dumps(schedule.state_dict(), allow_nan=False)})
            clone, resumed, again = build()
            meta = b.load_checkpoint(path, clone, resumed, expect=head)
            again.load_state_dict(json.loads(meta["scheduler"]))

        for i in range(6):
            trace = opt.run([net(x).square().mean()] * 2)
            if i == 0:
                resumed.lr *= .5
                with self.assertRaisesRegex(ValueError, "assignment"):
                    resumed.run([clone(x).square().mean()] * 2, verify=trace)
                self.assertEqual(schedule.state_dict(), again.state_dict())
                resumed.lr = opt.lr
            replay = resumed.run([clone(x).square().mean()] * 2, verify=trace)
            self.assertEqual(trace, replay)
            for p, q in zip(net.parameters(), clone.parameters(), strict=True):
                self.assertEqual((p._node.read(), opt._states[p]), (q._node.read(), resumed._states[q]))
            schedule.step()
            again.step()
            self.assertEqual(schedule.state_dict(), again.state_dict())
            self.assertEqual(opt.lr, resumed.lr)


if __name__ == "__main__":
    main()
