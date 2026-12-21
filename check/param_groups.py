#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Parameter groups, numerical replay, restart and failure atomicity without PyTorch."""

from importlib.util import find_spec
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main, skipUnless
from unittest.mock import patch

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import boros as b
from boros import nn, optim, safetensors
from boros.optim import lr_scheduler as lr
from boros.tensor import _RNG
from boros_run.records import decode_record, encode


class Model(nn.Module):
    """Equal shapes make the name and group-order checks observable."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter([.75, -1.])
        self.b = nn.Parameter([.125, 1.])
        self.c = nn.Parameter([.25, .5])

    def forward(self):
        return (self.a * self.b + self.c).square().mean()


def grouped(model):
    return optim.AdamW([
        dict(params=[model.a, model.c], lr=.04, betas=(.75, .9)),
        dict(params=model.b, weight_decay=0., betas=(.87, .96), eps=1e-6),
    ], lr=.02, weight_decay=.08)


def sequence(opt):
    return lr.SequentialLR(opt, [lr.LinearLR(opt, start_factor=.25, total_iters=2),
                                  lr.CosineAnnealingLR(opt, T_max=3)], [2])


def values(opt):
    return [(p._node.read(), opt._states.get(p), p.requires_grad,
             None if p.grad is None else p.grad._node.read()) for p in opt._params]


def snapshot(model, opt):
    return values(opt), opt.state_dict()["param_groups"], model.training, _RNG.getstate()


class Groups(TestCase):
    def setUp(self):
        b.manual_seed(704)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_defaults_and_ids(self):
        m = Model()
        members = [m.a, m.c]
        groups = [dict(params=members, lr=.125), dict(params=m.b, weight_decay=0.)]
        opt = optim.AdamW(.25, weight_decay=.2).bind(iter(groups))
        groups[0]["lr"] = 1.
        members.clear()
        self.assertEqual([g["lr"] for g in opt.param_groups], [.125, .25])
        self.assertEqual([g["weight_decay"] for g in opt.param_groups], [.2, 0.])
        self.assertEqual([g["params"] for g in opt.param_groups], [[m.a, m.c], [m.b]])
        record = opt.state_dict()
        self.assertEqual([g["params"] for g in record["param_groups"]], [[0, 1], [2]])
        record["param_groups"][0]["params"].reverse()
        self.assertEqual(opt.param_groups[0]["params"], [m.a, m.c])
        with self.assertRaisesRegex(ValueError, "multiple groups"):
            _ = opt.lr
        with self.assertRaisesRegex(ValueError, "multiple groups"):
            opt.lr = .1
        self.assertEqual(optim.SGD(params=[dict(params=m.a, lr=.5)]).lr, .5)

    def test_invalid_groups(self):
        m = Model()
        first = dict(params=[m.a])
        for groups in ([], [first, m.b], [m.b, first], [first, {}], [first, first],
                       [first, dict(params=[])], [first, dict(params=[m.c, m.a])],
                       [first, dict(params=m.a+m.c)], [dict(params={m.a, m.b})],
                       [dict(params=[m.a, m.a])], [first, dict(params=m.b, lr=math.nan)],
                       [first, dict(params=m.b, eps=0.)], [first, dict(params=m.c, momentum=.8)],
                       {m.a, m.b}, first, [m.a]*4097):
            with self.subTest(group_type=type(groups)), self.assertRaises(ValueError):
                optim.AdamW(groups)
        with self.assertRaisesRegex(ValueError, "momentum"):
            optim.SGD([first, dict(params=m.b, momentum=.3)])

    def test_one_call_and_independent_steps(self):
        for first, second in ((optim.SGD(.1), optim.SGD(.2)),
                              (optim.SGD(.1, .3), optim.SGD(.2, .75)),
                              (optim.Adam(.1, (.8, .9)), optim.Adam(.01, (.6, .95), .001)),
                              (optim.AdamW(.05, weight_decay=.1), optim.AdamW(.02, (.7, .9), 1e-6, 0.))):
            m, ref = Model(), Model()
            overrides = second.bind([ref.b]).state_dict()["param_groups"][0]
            opt = first.bind([dict(params=[m.a, m.c]), dict(overrides, params=m.b)])
            left, right = first.bind([ref.a, ref.c]), second.bind([ref.b])
            for i in range(8):
                if i == 4:
                    old = opt
                    opt = type(first)([dict(params=[m.a, m.c]), dict(params=m.b)])
                    opt.load_state_dict(old.state_dict())
                    self.assertEqual(values(opt), values(old))
                for j, (p, q) in enumerate(zip(m.parameters(), ref.parameters(), strict=True)):
                    p.grad = q.grad = None if (i+j) % 4 == 0 else b.tensor([.2*i, -.5*j])
                with patch("boros.optim.invoke", wraps=optim.invoke) as call:
                    opt.step()
                    call.assert_called_once()
                left.step()
                right.step()
                self.assertEqual(values(opt), values(left) + values(right))

    def test_bad_live_group(self):
        m = Model()
        opt = grouped(m)
        opt.run(m())
        m.a.grad = b.ones(2)
        before = values(opt)
        state = opt.state_dict()
        schedule = lr.StepLR(opt, 1)
        previous = schedule.state_dict()
        # Even an inactive group's beta edit would invalidate history on resume.
        for _ in range(2):
            opt.param_groups[1]["betas"] = (.8, .9)
            for action in (opt.step, lambda: opt.run(m.a.sum()), opt.state_dict, schedule.step,
                           lambda: b.save_checkpoint(self.root/"bad", m, opt)):
                with self.assertRaisesRegex(ValueError, "betas"):
                    action()
                self.assertEqual(schedule.state_dict(), previous)
                self.assertEqual(values(opt), before)
            self.assertFalse((self.root/"bad").exists())
            opt.load_state_dict(state)
        opt.param_groups[1]["params"][0] = nn.Parameter([0., 0.])
        for action in (opt.zero_grad, opt.step, opt.state_dict, lambda: opt.run(m()),
                       lambda: opt.load_state_dict(state)):
            with self.assertRaises(ValueError):
                action()
            self.assertEqual(values(opt), before)

    def test_whole_step_atomicity(self):
        m = Model()
        opt = optim.SGD([dict(params=[m.a, m.c]), dict(params=m.b, lr=2.**200)])
        m.a.grad, m.b.grad = b.ones(2), b.tensor([2.**500, 0.])
        before = values(opt)
        with self.assertRaisesRegex(ValueError, "rejected"):
            opt.step()
        self.assertEqual(values(opt), before)
        with self.assertRaises(ValueError):
            opt.run((m.a * nn.Parameter([1., 2.])).sum())
        self.assertEqual(values(opt), before)
        opt.param_groups[1]["lr"] = .1

        def altered():
            yield m()
            opt.param_groups[1]["lr"] = .2

        with self.assertRaisesRegex(ValueError, "optimizer changed"):
            opt.run(altered())
        self.assertEqual(values(opt), before)

    def test_bad_state(self):
        m = Model()
        opt = grouped(m)
        opt.run(m())
        before = snapshot(m, opt)
        for change in ("duplicate", "reverse", "bool", "slot", "negative", "step", "count", "field"):
            state = opt.state_dict()
            groups = state["param_groups"]
            groups[0]["lr"] = .8
            if change == "duplicate":
                groups[1]["params"] = [0]
            elif change == "reverse":
                groups.reverse()
            elif change == "bool":
                groups[0]["params"][0] = False
            elif change == "slot":
                state["state"][2]["exp_avg"] = b.zeros(3)
            elif change == "negative":
                state["state"][2]["exp_avg_sq"] = b.tensor([1., -1.])
            elif change == "step":
                state["state"][2]["step"] = False
            elif change == "count":
                groups.pop()
            else:
                groups[1]["unknown"] = 1.
            with self.subTest(change=change), self.assertRaises(ValueError):
                opt.load_state_dict(state)
            self.assertEqual(snapshot(m, opt), before)
        sgd = optim.SGD([dict(params=m.a), dict(params=m.b)])
        state = sgd.state_dict()
        state["param_groups"][1]["momentum"] = .5
        with self.assertRaisesRegex(ValueError, "momentum"):
            sgd.load_state_dict(state)
        self.assertFalse(sgd.state)

    def test_scheduler_validation(self):
        m = Model()
        opt = grouped(m)
        opt.param_groups[1]["lr"] = 2.**200
        scale = lr.ExponentialLR(opt, gamma=2.)
        before = scale.state_dict(), snapshot(m, opt)
        with self.assertRaises(ValueError):
            scale.step()
        self.assertEqual((scale.state_dict(), snapshot(m, opt)), before)
        epoch = sequence(opt)
        state = epoch.state_dict()
        state["_schedulers"][1]["base_lrs"].pop()
        before = epoch.state_dict(), snapshot(m, opt)
        with self.assertRaises(ValueError):
            epoch.load_state_dict(state)
        self.assertEqual((epoch.state_dict(), snapshot(m, opt)), before)
        with self.assertRaises(ValueError):
            lr.ReduceLROnPlateau(opt, min_lr=[.1])
        plateau = lr.ReduceLROnPlateau(opt, min_lr=[.01, .02])
        plateau.min_lrs.clear()
        record = plateau.state_dict()
        record["min_lr"].pop()
        with self.assertRaises(ValueError):
            plateau.load_state_dict(record)
        self.assertEqual(plateau.min_lrs, [.01, .02])

    def test_checkpoint_replay(self):
        m = Model()
        opt = grouped(m)
        scheduler = sequence(opt)
        opt.run([m.a.square().sum()]*2)
        opt.run(m(), max_grad_norm=.25)
        scheduler.step()
        path = self.root/"checkpoint"
        meta = {"schedule": json.dumps(scheduler.state_dict(), allow_nan=False)}
        head = b.save_checkpoint(path, m, opt, metadata=meta)
        clone = Model()
        other = optim.AdamW([dict(params=[clone.a, clone.c]), dict(params=clone.b)])
        again = sequence(other)
        read = b.load_checkpoint(path, clone, other, expect=head)
        again.load_state_dict(json.loads(read["schedule"]))
        self.assertEqual(head, b.save_checkpoint(self.root/"resaved", clone, other, metadata=read))
        with b.session():
            for _ in range(6):
                trace = opt.run([m()]*2, max_grad_norm=.17)
                rate = other.param_groups[1]["lr"]
                other.param_groups[1]["lr"] += .001
                before = values(other)
                with self.assertRaisesRegex(ValueError, "assignment"):
                    other.run([clone()]*2, max_grad_norm=.17, verify=trace)
                self.assertEqual(values(other), before)
                other.param_groups[1]["lr"] = rate
                other.run([clone()]*2, max_grad_norm=.17, verify=trace)
                self.assertEqual(values(other), values(opt))
                scheduler.step()
                again.step()
                self.assertEqual(again.state_dict(), scheduler.state_dict())

    def test_checkpoint_group_binding(self):
        m, clone = Model(), Model()
        opt, other = grouped(m), grouped(clone)
        opt.run(m())
        other.run(clone())
        clone.eval()
        clone.b.grad = b.ones(2)
        path = self.root/"checkpoint"
        b.save_checkpoint(path, m, opt)
        before = snapshot(clone, other)
        for params in ([dict(params=clone.a), dict(params=[clone.c, clone.b])],
                       [dict(params=[clone.c, clone.a]), dict(params=clone.b)],
                       [dict(params=[clone.a, clone.c]), dict(params=m.b)], clone.parameters()):
            wrong = optim.AdamW(params)
            with self.assertRaises(ValueError):
                b.load_checkpoint(path, clone, wrong)
            self.assertEqual(snapshot(clone, other), before)
        with self.assertRaisesRegex(ValueError, "different model"):
            b.save_checkpoint(self.root/"foreign", clone, opt)
        tensors, metadata = safetensors._deserialize(path.read_bytes())
        for i, change in enumerate(("reverse", "count", "type", "bad_rate", "extra", "legacy")):
            record = decode_record(metadata["boros_training"].encode())
            groups = record["body"]["optimizer"]
            if change == "reverse":
                groups.reverse()
            elif change == "count":
                groups.pop()
            elif change == "type":
                groups[1]["settings"] = optim.describe(optim.Adam())
            elif change == "bad_rate":
                groups[1]["settings"]["lr"] = "000000000000f87f"
            elif change == "extra":
                groups[1]["extra"] = []
            else:
                record["body"]["format"] = "BOROS-GRAPH-1"
            damaged = self.root/f"bad{i}"
            safetensors.save_file(tensors, damaged, {"boros_training": encode(record).decode()})
            with self.subTest(change=change), self.assertRaises(ValueError):
                b.load_checkpoint(damaged, clone, other)
            self.assertEqual(snapshot(clone, other), before)

    def test_group_slot_layout(self):
        m, clone = Model(), Model()
        opt = optim.SGD([dict(params=[m.a, m.b], momentum=.45), dict(params=m.c, momentum=.7)])
        opt.run(m())
        path = self.root/"momentum"
        head = b.save_checkpoint(path, m, opt)
        other = optim.SGD([dict(params=[clone.a, clone.b]), dict(params=clone.c)])
        b.load_checkpoint(path, clone, other, expect=head)
        self.assertEqual(snapshot(m, opt), snapshot(clone, other))
        # Restore both momentum buffers into an optimizer created without them.
        trace = opt.run(m(), max_grad_norm=.05)
        other.run(clone(), max_grad_norm=.05, verify=trace)
        self.assertEqual(snapshot(m, opt), snapshot(clone, other))

        tensors, metadata = safetensors._deserialize(path.read_bytes())
        record = decode_record(metadata["boros_training"].encode())
        record["body"]["optimizer"][1]["settings"]["momentum"] = "00"*8
        invalid = self.root/"mixed"
        safetensors.save_file(tensors, invalid, {"boros_training": encode(record).decode()})
        before = snapshot(clone, other)
        with self.assertRaisesRegex(ValueError, "momentum"):
            b.load_checkpoint(invalid, clone, other)
        self.assertEqual(snapshot(clone, other), before)

    def test_legacy_snapshot(self):
        # Recorded before parameter groups were added. A single explicit
        # group must produce the same bytes as the old flat API.
        model = nn.Linear(2, 1)
        opt = optim.AdamW([dict(params=model.parameters())], lr=.01)
        schedule = lr.LinearLR(opt, .25, total_iters=3)
        x, y = b.tensor([[1., 2.], [-2., 1.]]), b.tensor([[.3], [-.5]])
        opt.run([(model(x)-y).square().mean()]*3)
        schedule.step()
        meta = {"schedule": json.dumps(schedule.state_dict(), allow_nan=False)}
        path = self.root/"legacy"
        head = b.save_checkpoint(path, model, opt, metadata=meta)
        self.assertEqual(head, "726250c9391daf56d64bb121d0107defbdfa56ad2cb6d0f3ab1994dd72b13f6f")
        tensors, metadata = safetensors._deserialize(path.read_bytes())
        record = decode_record(metadata["boros_training"].encode())
        self.assertEqual(record["body"]["format"], "BOROS-GRAPH-1")
        record["body"]["optimizer"]["params"] = [0, 1]
        invalid = self.root/"invalid"
        safetensors.save_file(tensors, invalid, {"boros_training": encode(record).decode()})
        before = snapshot(model, opt)
        with self.assertRaises(ValueError):
            b.load_checkpoint(invalid, model, opt)
        self.assertEqual(snapshot(model, opt), before)

    @skipUnless(find_spec("cryptography"), "install cryptography for signed continuation")
    def test_signed_groups(self):
        from boros_run.signing import generate

        m, clone = Model(), Model()
        opt, other = grouped(m), grouped(clone)
        opt.run(m())
        key = self.root/"key"
        generate(key)
        path = self.root/"signed"
        head = b.save_checkpoint(path, m, opt, sign_with=key)
        b.load_checkpoint(path, clone, other, owner=key/"public.hex", expect=head)
        self.assertEqual(snapshot(m, opt), snapshot(clone, other))
        with self.assertRaisesRegex(ValueError, "sign_with"):
            b.save_checkpoint(self.root/"unsigned", clone, other)


if __name__ == "__main__":
    main()
