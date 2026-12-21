#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Checked packing, sequence isolation and exact training replay."""

from itertools import count, repeat
from pathlib import Path
import sys
from unittest import TestCase, main

if not sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boros as b
from boros import nn
from boros.nn.utils import rnn
from boros.nn.utils.rnn import PackedSequence


class Packing(TestCase):
    def test_layout_and_gradient(self):
        x = b.tensor([[1, 2, 9, 9], [3, 9, 9, 9], [4, 5, 6, 9]], requires_grad=True)
        seq = rnn.pack_padded_sequence(x, b.tensor([2, 1, 3]), True, False)
        self.assertIs(type(seq), PackedSequence)
        self.assertEqual(seq.data.tolist(), [4, 1, 3, 5, 2, 6])
        self.assertEqual(seq.batch_sizes.tolist(), [3, 2, 1])
        self.assertEqual(seq.sorted_indices.tolist(), [2, 0, 1])
        self.assertEqual(seq.unsorted_indices.tolist(), [1, 2, 0])
        # Editing public metadata must not corrupt the verified maps.
        seq.sorted_indices.copy_(b.zeros(3))
        seq.batch_sizes.copy_(b.ones(3))
        out, lengths = rnn.pad_packed_sequence(seq, padding_value=-5, total_length=4)
        self.assertEqual(lengths.tolist(), [2, 1, 3])
        self.assertEqual(out.tolist(), [[1, 3, 4], [2, -5, 5], [-5, -5, 6], [-5, -5, -5]])
        out.backward(b.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]))
        self.assertEqual(x.grad.tolist(), [[1, 4, 0, 0], [2, 0, 0, 0], [3, 6, 9, 0]])

    def test_repeated_and_tied(self):
        a = b.randn(1, 2, 3, requires_grad=True)
        z = b.randn(3, 2, 3, requires_grad=True)
        packed = rnn.pack_sequence([a, z, a], enforce_sorted=False)
        self.assertEqual(packed.sorted_indices.tolist(), [1, 0, 2])
        self.assertEqual(packed.data.shape, (5, 2, 3))
        twice = packed.with_data(2*packed.data)
        out, lengths = rnn.pad_packed_sequence(twice, batch_first=True, padding_value=-3)
        self.assertEqual(out.shape, (3, 3, 2, 3))
        self.assertEqual(lengths.tolist(), [1, 3, 1])
        self.assertEqual(out[2, 1:].tolist(), b.full((2, 2, 3), -3).tolist())
        result = rnn.unpack_sequence(twice)
        for actual, original in zip(result, (a, z, a), strict=True):
            self.assertEqual(actual.tolist(), (2*original).tolist())
        sum((i+1)*y.sum() for i, y in enumerate(result)).backward()
        self.assertEqual(a.grad.tolist(), b.full(a.shape, 8).tolist())
        self.assertEqual(z.grad.tolist(), b.full(z.shape, 4).tolist())

    def test_padding_side(self):
        short = b.tensor([1.], requires_grad=True)
        long = b.tensor([2., 3., 4.], requires_grad=True)
        values = [short, long]
        left = rnn.pad_sequence(values, batch_first=True, padding_value=-1, padding_side="left")
        right = rnn.pad_sequence(values)
        self.assertEqual(left.tolist(), [[-1, -1, 1], [2, 3, 4]])
        self.assertEqual(right.tolist(), [[1, 2], [0, 3], [0, 4]])
        (left[:, 0].sum()+right[0].sum()).backward()
        self.assertEqual(short.grad.tolist(), [1])
        self.assertEqual(long.grad.tolist(), [2, 0, 0])
        with self.assertRaises(ValueError):
            rnn.pad_sequence(values, padding_side="both")

    def test_sorted_and_limit(self):
        x = b.ones(2048, 2)
        seq = rnn.pack_padded_sequence(x, [2048, 2048])
        self.assertIsNone(seq.sorted_indices)
        self.assertIsNone(seq.unsorted_indices)
        self.assertEqual(seq.data.shape, (4096,))
        self.assertEqual(rnn.pad_packed_sequence(seq)[0].tolist(), x.tolist())
        with self.assertRaisesRegex(ValueError, "4,096"):
            rnn.pack_padded_sequence(b.ones(2049, 2), [2049, 2048])
        # Legal total rows even though the original padded area exceeds 4,096.
        data = rnn.pack_padded_sequence(b.ones(4096, 2), [4095, 1])
        self.assertEqual(rnn.pad_packed_sequence(data)[0].shape, (4095, 2))

    def test_invalid_inputs(self):
        x = b.ones(3, 2, 4)
        for lengths in (None, [], [1], [3, 2, 1], [3, -1], [2, 3], [0, 0], [4, 1],
                        [3, True], [3, 1.5], [3, float("nan")], [10**500, 3],
                        count(), range(10**100), {1, 2}, b.tensor([[3, 1]]),
                        b.tensor([3, 1.5]), b.tensor([3, 1], requires_grad=True)):
            with self.assertRaises(ValueError):
                rnn.pack_padded_sequence(x, lengths)
        seq = rnn.pack_padded_sequence(x, [3, 1])
        for fn in (lambda: rnn.pack_padded_sequence(b.ones(3), [3]),
                   lambda: rnn.pack_padded_sequence(x, [3, 1], batch_first=1),
                   lambda: rnn.pack_padded_sequence(x, [3, 1], enforce_sorted=None),
                   lambda: rnn.pad_packed_sequence(seq, padding_value=float("inf")),
                   lambda: rnn.pad_packed_sequence(seq, total_length=2),
                   lambda: rnn.pad_packed_sequence(seq, total_length=10**100),
                   lambda: rnn.pad_packed_sequence(x), lambda: rnn.pack_sequence([]),
                   lambda: rnn.pack_sequence(repeat(x)), lambda: rnn.pack_sequence([x, b.ones(1)]),
                   lambda: rnn.pack_sequence([b.ones(1), b.ones(2)]),
                   lambda: seq.with_data(b.ones(3, 1)),
                   lambda: nn.RNN(3, 4)(seq), lambda: nn.RNN(4, 2)(seq, b.zeros(1, 1, 2)),
                   lambda: nn.GRU(1, 1)(rnn.pack_sequence([b.ones(2)])),
                   lambda: nn.LSTM(4, 2)(seq, (b.zeros(1, 2, 2), b.zeros(1, 2, 1))),
                   lambda: nn.GRU(1, 1)(rnn.pack_sequence([b.ones(512, 1)]))):
            with self.assertRaises(ValueError):
                fn()

    def test_malformed_metadata(self):
        x = b.ones(6, 1)
        for sizes in ((), [3, 1], [3, 1, 2], [6, 0], [1, 5], [10**200], repeat(1)):
            with self.assertRaises(ValueError):
                rnn.PackedSequence(x, sizes)
        for order, inverse in (([0, 2], None), ([1, 2, 3], None), ([1, 2, -1], None),
                               ([1, 1, 0], None), ([0, 1, 10**400], None), (count(), None),
                               (None, [0, 1, 2]), ([2, 0, 1], [2, 0, 1]),
                               ([0, 1, 2], [1, 1, 2]), ([0, 1, 2], repeat(0))):
            with self.assertRaises(ValueError):
                rnn.PackedSequence(x, [3, 2, 1], order, inverse)
        seq = rnn.PackedSequence(x, [3, 2, 1], b.tensor([2, 0, 1]))
        self.assertEqual(seq.unsorted_indices.tolist(), [1, 2, 0])


class Recurrent(TestCase):
    def setUp(self):
        b.manual_seed(37)

    def test_against_individual_sequences(self):
        lengths = [2, 5, 3, 1, 3]
        data = [b.randn(n, 2) for n in lengths]
        packed = rnn.pack_sequence(data, enforce_sorted=False)
        h, c = b.randn(4, 5, 3), b.randn(4, 5, 5)
        for layer in (nn.RNN(2, 3, 2, bidirectional=True),
                      nn.GRU(2, 3, 2, bidirectional=True, batch_first=True),
                      nn.LSTM(2, 5, 2, bidirectional=True, proj_size=3)):
            lstm = isinstance(layer, nn.LSTM)
            with b.no_grad():
                y, state = layer(packed, (h, c) if lstm else h)
                self.assertFalse(y.data.requires_grad)
                for i, actual in enumerate(rnn.unpack_sequence(y)):
                    initial = (h[:, i], c[:, i]) if lstm else h[:, i]
                    expected, target = layer(data[i], initial)
                    self.assertEqual(actual.tolist(), expected.tolist())
                    if lstm:
                        for j in (0, 1):
                            self.assertEqual(state[j][:, i].tolist(), target[j].tolist())
                    else:
                        self.assertEqual(state[:, i].tolist(), target.tolist())

    def test_gradients_are_disjoint(self):
        layer = nn.LSTM(2, 4, 2, proj_size=2, bidirectional=True)
        for item in range(3):
            x = b.randn(3, 5, 2, requires_grad=True)
            h = b.randn(4, 3, 2, requires_grad=True)
            c = b.randn(4, 3, 4, requires_grad=True)
            lengths = [2, 1, 4]
            seq = rnn.pack_padded_sequence(x, lengths, True, False)
            y, (hn, cn) = layer(seq, (h, c))
            out, _ = rnn.pad_packed_sequence(y, batch_first=True, total_length=5)
            (out[item].sum()+hn[:, item].sum()+cn[:, item].sum()).backward()
            for i, n in enumerate(lengths):
                self.assertEqual(x.grad[i, n:].abs().max().item(), 0.)
                for grad in (x.grad[i, :n], h.grad[:, i], c.grad[:, i]):
                    self.assertEqual(grad.abs().max().item() > 0, i == item)

    def test_exact_replay(self):
        model, copy = (nn.LSTM(2, 4, 2, bidirectional=True, proj_size=2, dropout=.25)
                       for _ in range(2))
        copy.load_state_dict(model.state_dict())
        rule = b.optim.AdamW(lr=.004, weight_decay=.03)
        fast, eager = rule.bind(model.parameters()), rule.bind(copy.parameters())
        batches = [(b.randn(3, 4, 2), ns) for ns in ([1, 4, 2], [2, 2, 1], [3, 1, 4])]

        def loss(net, batch):
            seq = rnn.pack_padded_sequence(*batch, batch_first=True, enforce_sorted=False)
            y, (h, c) = net(seq)
            out, _ = rnn.pad_packed_sequence(y, total_length=4)
            return out.square().mean() + h.square().mean() + c.square().mean()

        b.manual_seed(41)
        run = fast.run(loss(model, batch) for batch in batches)
        self.assertTrue(run.verify())
        b.manual_seed(41)
        for batch, expected in zip(batches, run.losses, strict=True):
            eager.zero_grad()
            actual = loss(copy, batch)
            self.assertEqual(actual.item(), expected)
            actual.backward()
            eager.step()
        for p, q in zip(model.parameters(), copy.parameters(), strict=True):
            self.assertEqual(p.tolist(), q.tolist())
            for key in ("exp_avg", "exp_avg_sq"):
                self.assertEqual(fast.state[p][key].tolist(), eager.state[q][key].tolist())


if __name__ == "__main__":
    with b.session():
        main()
