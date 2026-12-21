#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recurrent gates, state layout, gradient boundaries and exact continuation."""

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn, optim


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def values(model):
    return {k: p.tolist() for k, p in model.state_dict().items()}


class Cells(TestCase):
    def setUp(self):
        b.manual_seed(123)

    def test_gate_equations(self):
        wi, wh = [.3, -.4, .2, -.3], [.1, -.9, .4, .25]
        bi, bh = [.4, -.2, -.1, .7], [.1, .2, .9, -.2]
        x, h, c = 1.25, -.75, .5

        def cell(kind, gates):
            net = kind(1, 1)
            net.load_state_dict({"weight_ih": [[v] for v in wi[:gates]],
                                 "weight_hh": [[v] for v in wh[:gates]],
                                 "bias_ih": bi[:gates], "bias_hh": bh[:gates]})
            return net

        a = [x*w + v for w, v in zip(wi, bi, strict=True)]
        r = [h*w + v for w, v in zip(wh, bh, strict=True)]
        xt, ht = b.tensor([x]), b.tensor([h])
        out = cell(nn.RNNCell, 1)(xt, ht)
        self.assertAlmostEqual(out.item(), math.tanh(a[0] + r[0]), places=14)
        reset, update = sigmoid(a[0] + r[0]), sigmoid(a[1] + r[1])
        candidate = math.tanh(a[2] + reset*r[2])
        out = cell(nn.GRUCell, 3)(xt, ht)
        self.assertAlmostEqual(out.item(), (1-update)*candidate + update*h, places=14)
        i, f, g, o = [u+v for u, v in zip(a, r, strict=True)]
        cn = sigmoid(f)*c + sigmoid(i)*math.tanh(g)
        out, memory = cell(nn.LSTMCell, 4)(xt, (ht, b.tensor([c])))
        self.assertAlmostEqual(memory.item(), cn, places=14)
        self.assertAlmostEqual(out.item(), sigmoid(o)*math.tanh(cn), places=14)

    def test_parameters(self):
        model = nn.LSTM(3, 4, 2, bidirectional=True, proj_size=2)
        initial = values(model)
        self.assertEqual(len(model.all_weights), 4)
        self.assertIs(model.all_weights[3][-1], model.weight_hr_l1_reverse)
        self.assertEqual(model.weight_ih_l1_reverse.shape, (16, 4))
        self.assertEqual(model.weight_hh_l0.shape, (16, 2))
        self.assertEqual(model.weight_hr_l0.shape, (2, 4))
        ids = [id(p) for p in model.parameters()]
        model.reset_parameters()
        self.assertNotEqual(values(model), initial)
        b.manual_seed(123)
        model.reset_parameters()
        self.assertEqual([id(p) for p in model.parameters()], ids)
        self.assertEqual(values(model), initial)
        for p in model.parameters():
            self.assertTrue(all(abs(v) <= .5 for v in p.flatten().tolist()))
        cell = nn.GRUCell(2, 1, bias=False)
        self.assertIsNone(cell.bias_ih)
        self.assertIsNone(cell.bias_hh)
        self.assertEqual(list(cell.state_dict()), ["weight_ih", "weight_hh"])

    def test_configuration_errors(self):
        for fn in (lambda: nn.GRUCell(1, 1366), lambda: nn.LSTMCell(1, 1025),
                   lambda: nn.RNN(2, 2049, bidirectional=True),
                   lambda: nn.LSTM(4096, 1024, 2), lambda: nn.RNN(0, 2),
                   lambda: nn.RNNCell(3, 0), lambda: nn.GRU(1, 1, 0),
                   lambda: nn.RNN(1, 1, nonlinearity="gelu"),
                   lambda: nn.RNNCell(3, 4, nonlinearity="sigmoid"),
                   lambda: nn.LSTM(1, 3, proj_size=3), lambda: nn.LSTM(1, 3, proj_size=-1),
                   lambda: nn.GRU(1, 1, device="cuda"), lambda: nn.GRUCell(2, 2, dtype="float32"),
                   lambda: nn.GRU(1, 1, bias=2), lambda: nn.LSTM(2, 2, batch_first=1),
                   lambda: nn.RNN(2, 2, bidirectional="yes"), lambda: nn.LSTM(2, 2, dropout=True),
                   lambda: nn.LSTM(2, 2, dropout=-.2), lambda: nn.LSTM(2, 2, dropout=1.1)):
            with self.assertRaises(ValueError):
                fn()
        with self.assertWarnsRegex(UserWarning, "no effect"):
            nn.GRU(2, 3, dropout=.5)


class Sequences(TestCase):
    def setUp(self):
        b.manual_seed(781)

    def test_reverse_and_unbatched(self):
        model = nn.LSTM(3, 5, 2, batch_first=True, bidirectional=True, proj_size=2)
        x = b.randn(2, 4, 3)
        out, (h, c) = model(x)
        self.assertEqual((out.shape, h.shape, c.shape), ((2, 4, 4), (4, 2, 2), (4, 2, 5)))
        self.assertEqual(out[:, -1, :2].tolist(), h[-2].tolist())
        self.assertEqual(out[:, 0, 2:].tolist(), h[-1].tolist())
        with b.no_grad():
            y, (hy, cy) = model(x[1])
        self.assertFalse(y.requires_grad or hy.requires_grad or cy.requires_grad)
        self.assertEqual(y.tolist(), out[1].tolist())
        self.assertEqual(hy.tolist(), h[:, 1].tolist())
        self.assertEqual(cy.tolist(), c[:, 1].tolist())

    def test_chunk_gradient(self):
        model = nn.LSTM(2, 4, num_layers=2, proj_size=3, batch_first=True)
        x = b.randn(2, 5, 2, requires_grad=True)
        whole, _ = model(x)
        first, carry = model(x[:, :3])
        end, _ = model(x[:, 3:], carry)
        self.assertEqual(b.cat((first, end), 1).tolist(), whole.tolist())
        end.sum().backward()
        self.assertGreater(x.grad[:, :3].abs().sum().item(), 0)
        x.grad = None
        last, _ = model(x[:, 3:], tuple(v.detach() for v in carry))
        last.sum().backward()
        self.assertEqual(x.grad[:, :3].abs().sum().item(), 0)
        self.assertGreater(x.grad[:, 3:].abs().sum().item(), 0)

    def test_dropout_between_layers(self):
        model = nn.GRU(2, 4, num_layers=2, dropout=.5)
        a, z = nn.GRU(2, 4), nn.GRU(4, 4)
        state = model.state_dict()
        for i, layer in enumerate((a, z)):
            layer.load_state_dict({k: state[k.replace("_l0", f"_l{i}")] for k in layer.state_dict()})
        x = b.randn(4, 3, 2)
        first, h0 = a(x)
        for training in (True, False):
            b.manual_seed(77)
            expected, h1 = z(nn.functional.dropout(first, .5, training))
            b.manual_seed(77)
            out, h = model.train(training)(x)
            self.assertEqual(out.tolist(), expected.tolist())
            self.assertEqual(h.tolist(), b.cat((h0, h1)).tolist())

    def test_bad_inputs(self):
        layer = nn.LSTM(2, 4, proj_size=3, batch_first=True)
        x = b.randn(3, 5, 2)
        h, c = b.zeros(1, 3, 3), b.zeros(1, 3, 4)
        for fn in (lambda: layer(x, h), lambda: layer(x, (h,)), lambda: layer(x, (c, h)),
                   lambda: layer(x, (h, b.zeros(1, 1, 4))), lambda: layer(x[0], (h, c)),
                   lambda: layer(b.ones(2)), lambda: layer(b.ones(2, 3, 1, 2)),
                   lambda: layer(b.ones(3, 3)), lambda: layer(b.ones(3, 2, dtype=b.bool)),
                   lambda: nn.GRU(2, 4)(x, (h, c)), lambda: nn.RNNCell(2, 4)(x),
                   lambda: nn.GRUCell(2, 3)(x[0], b.zeros(1, 3)),
                   lambda: nn.LSTMCell(2, 4)(x[0], (b.zeros(5, 4), b.zeros(4)))):
            with self.assertRaises(ValueError):
                fn()
        with self.assertRaisesRegex(ValueError, "PackedSequence"):
            layer((x, [3, 1]))
        with self.assertRaisesRegex(ValueError, "graph limit"):
            nn.GRU(1, 1, bidirectional=True)(b.ones(256, 1, 1))


class Training(TestCase):
    def setUp(self):
        b.manual_seed(17)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_closed_schedule(self):
        model, copy = (nn.GRU(2, 3, 2, batch_first=True, bidirectional=True,
                              dropout=.25) for _ in range(2))
        copy.load_state_dict(model.state_dict())
        rule = optim.SGD(lr=.02, momentum=.7)
        fast, eager = rule.bind(model.parameters()), rule.bind(copy.parameters())
        batches = [b.randn(2, length, 2) for length in (1, 2, 4)]

        def loss(net, x):
            out, h = net(x)
            return out.square().mean() + .5*h.square().mean()

        b.manual_seed(47)
        run = fast.run(loss(model, x) for x in batches)
        self.assertTrue(run.verify())
        b.manual_seed(47)
        for x, expected in zip(batches, run.losses, strict=True):
            eager.zero_grad()
            actual = loss(copy, x)
            actual.backward()
            self.assertEqual(actual.item(), expected)
            eager.step()
        self.assertEqual(values(model), values(copy))
        for p, q in zip(model.parameters(), copy.parameters(), strict=True):
            self.assertEqual(fast.state[p]["momentum_buffer"].tolist(),
                             eager.state[q]["momentum_buffer"].tolist())

    def test_checkpoint_continuation(self):
        def make(dropout=.25, first=True):
            net = nn.LSTM(2, 4, 2, batch_first=first, bidirectional=True,
                          dropout=dropout, proj_size=3)
            return net, optim.AdamW(net.parameters(), lr=.003)

        x = b.randn(3, 4, 2)

        def step(net, optimizer):
            optimizer.zero_grad()
            out, (h, c) = net(x)
            value = out.square().mean() + .1*(h.square().mean() + c.square().mean())
            value.backward()
            optimizer.step()
            return value.item()

        pair = make()
        step(*pair)
        path = self.root/"saved"
        head = b.save_checkpoint(path, *pair)
        losses = [step(*pair) for _ in range(2)]
        final = b.save_checkpoint(self.root/"final", *pair)
        copy = make()
        copy[0].eval()
        b.load_checkpoint(path, *copy, expect=head)
        self.assertTrue(copy[0].training)
        self.assertEqual([step(*copy) for _ in range(2)], losses)
        self.assertEqual(b.save_checkpoint(self.root/"continued", *copy), final)
        for different in (make(dropout=.5), make(first=False)):
            with self.assertRaisesRegex(ValueError, "structure"):
                b.load_checkpoint(path, *different, expect=head)

    def test_checkpoint_activation(self):
        for cls in (nn.RNN, nn.RNNCell):
            a = cls(2, 3, nonlinearity="tanh")
            z = cls(2, 3, nonlinearity="relu")
            path = self.root/cls.__name__
            head = b.save_checkpoint(path, a, optim.SGD(a.parameters()))
            with self.assertRaisesRegex(ValueError, "structure"):
                b.load_checkpoint(path, z, optim.SGD(z.parameters()), expect=head)


if __name__ == "__main__":
    main()
