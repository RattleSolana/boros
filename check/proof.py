#!/usr/bin/env python3
"""Check the positive and negative whole-program verdicts in a fresh workspace."""

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARIES = [
    "rattle/" + name for name in (
        "attention", "backward", "batched", "boros", "checkpoint", "classification",
        "dense", "dense_codec", "graph_math", "graph_packet", "graph_steps", "linalg", "momentum",
        "objective", "optim", "optim_packet", "parallel", "routing", "sequential", "tape",
    )
] + [
    "examples/sequential_fit/net_packet",
    "examples/indexed_fit/indexed_packet",
    "examples/permutation/epoch_order",
    "examples/dense_net/wide_packet",
]
PROGRAMS = [
    "examples/graph",
    "examples/graph_session",
    "examples/graph_train",
    "examples/products",
    "examples/dense_net",
    "examples/dense_verify",
    "examples/dense_predict",
    "examples/dense_diff",
    "examples/regression",
    "examples/workflow",
    "examples/replay",
    "examples/pullback",
    "examples/threads",
    "examples/momentum_fit",
    "examples/linear_fit",
    "examples/indexed_fit",
    "examples/indexed_verify_net",
    "examples/permutation",
    "examples/classify_net",
    "examples/sequential_fit",
    "examples/sequential_fit/verify_net",
    "examples/sequential_fit/train_net",
    "examples/sequential_fit/predict_net",
    "examples/sequential_fit/diff_net",
    "verify",
]
# Each edit must fail for a specific reason. A compiler crash, an unrelated
# type error or an unavailable dependency cannot pass these controls.
CONTROLS = [
    (
        "rattle/linalg/src/tiled.rt",
        "copy_chunk_at(b, t * n + col)",
        "copy_chunk_at(b, t * n)",
        "known.loop-t.tile ++ known.copy_chunk_at-cells.result",
        "pack the first panel for every column",
    ),
    (
        "rattle/linalg/src/lanes.rt",
        "let q = z * y;",
        "let q = x * y;",
        "known.splat-z.ensures.value, known.from_array-y.ensures.value",
        "reuse the first coefficient in the second row",
    ),
    (
        "rattle/linalg/src/tiled.rt",
        "base + (row + 1) * n + col, second",
        "base + row * n + col, second",
        "grind_qf only known.write-lower.ensures.value",
        "overwrite the first row with the second row",
    ),
    (
        "rattle/linalg/src/tiled.rt",
        "chunk_at_mut(out.as_mut_slice(), position)",
        "chunk_at_mut(out.as_mut_slice(), 0)",
        "append_assoc (take known.args.position known.args.out)",
        "overwrite the prefix at the first output slot",
    ),
    (
        "rattle/linalg/src/tiled.rt",
        "tail::<4>(out, a, b, m, k, n, base, col)",
        "tail::<4>(out, a, b, m, k, n, base, 0)",
        "goal loop-col-preserved-3",
        "read the four-column tail from the first column",
    ),
    (
        "rattle/graph_steps/src/lib.rt",
        "if unused.len() != 0",
        "if unused.len() > 1",
        "goal returns-clause-sound",
        "allowing trailing bytes after a repeated training graph",
    ),
    (
        "rattle/graph_steps/src/lib.rt",
        "let (rules, rest) = tail.split_at(width);",
        "let (rules, rest) = settings.split_at(width);",
        "goal loop-i-preserved",
        "reusing the first rule on every update",
    ),
    (
        "rattle/routing/src/lib.rt",
        "let start = base + i * stride;",
        "let start = base + i * 0;",
        "goal fails, where it asks for `known.borrow-extend_from_slice.new ≡ windows known.args.values.now",
        "ignoring the input stride for a row window",
    ),
    (
        "rattle/routing/src/lib.rt",
        "add_at(out, start + i, values[i])",
        "add_at(out, start + i, values[0])",
        "expected type `get_elem? known.args.values.now known.loop-i.i ≡ some",
        "using the first gradient for every cell of a row window",
    ),
    (
        "rattle/graph_steps/src/lib.rt",
        "nodes.push(Node::input(copy, 2))",
        "nodes.push(Node::input(copy, 0))",
        "goal fails, where it asks for `known.borrow-push.new ≡ prefix known.args.ps.now (suc known.loop-i.i)`",
        "disconnecting the live parameters from the training tape",
    ),
    (
        "rattle/graph_steps/src/lib.rt",
        "Tensor::full(1, 1, 1.0)",
        "Tensor::full(1, 1, 0.0)",
        "goal fails, where it asks for `gs ≡ backward known.in-Some.field-0.0 unit_seed`",
        "zeroing the reverse seed for the training loss",
    ),
    (
        "rattle/graph_steps/src/lib.rt",
        "maybe(1.0e-6)",
        "maybe(1.0e-3)",
        "goal returns-then-ratio-lt-clause-sound",
        "changing the clipping denominator",
    ),
    (
        "rattle/graph_steps/src/lib.rt",
        "apply(p, g, &s, scale)",
        "apply(p, g, &s, 1.0)",
        "goal returns-clause-sound",
        "ignoring the clipping factor during an update",
    ),
    (
        "rattle/graph_steps/src/lib.rt",
        "if tail.len() != 0",
        "if tail.len() > 8",
        "goal returns-clause-sound",
        "allowing an extra word after a training schedule",
    ),
    (
        "rattle/graph_steps/src/lib.rt",
        "changes(&expected, claim)",
        "changes(claim, claim)",
        "goal returns-clause-sound",
        "reporting an all-zero graph difference without comparing the replay",
    ),
    (
        "rattle/batched/src/lib.rt",
        "plane(ys, ysize, i)",
        "plane(ys, ysize, 0)",
        "goal fails, where it asks for `known.append_product-out.result ≡ products",
        "using the first right plane for every product",
    ),
    (
        "rattle/linalg/src/lib.rt",
        "product(a, b, m, k, n, true, prefix)",
        "product(a, b, m, k, n, true, Vec::new())",
        "goal returns-clause-size",
        "discarding the products of earlier planes",
    ),
    (
        "rattle/graph_math/src/lib.rt",
        "x, g, x.cols(), y.rows(), true, false",
        "x, g, x.cols(), y.rows(), false, false",
        "goal returns-then-op-eq25-clause-sound",
        "skipping the left transpose in a batched pullback",
    ),
    (
        "rattle/attention/src/lib.rt",
        "if 0.0 < flag { return objective::weight(x, high); }",
        "if 0.0 <= flag { return objective::weight(x, high); }",
        "goal returns-then-flag-clause-sound",
        "including hidden scores in the attention denominator",
    ),
    (
        "rattle/tape/src/lib.rt",
        "if op == 26 && y.active { return None; }",
        "if op == 26 && x.active { return None; }",
        "goal fails, where it asks for `◌≡◌ {A = Bool} (get_or known.args.nodes.now known.args.b (0, 0, 0, 0, false, (0, 0, []), [])).4 false`",
        "accepting a tracked attention mask",
    ),
    (
        "rattle/routing/src/lib.rt",
        "choose(values, index)",
        "choose(values, 0)",
        "goal loop-i-preserved",
        "gathering the first value for every index",
    ),
    (
        "rattle/routing/src/lib.rt",
        "maybe(out[index]) + maybe(value)",
        "maybe(out[index]) - maybe(value)",
        "goal fails, where it asks for `xs ≡ add_at",
        "subtracting a contribution from a repeated index",
    ),
    (
        "rattle/tape/src/lib.rt",
        "x.value.cols(), node.op == 20",
        "x.value.cols(), node.op == 21",
        "goal returns-then-op-eq21-clause-sound",
        "using gather instead of scatter for the gather pullback",
    ),
    (
        "rattle/routing/src/lib.rt",
        "out[i * n + best] = gs[i];",
        "out[i * n] = gs[i];",
        "goal fails, where it asks for `known.borrow-deref_mut.new ≡ distribute",
        "sending every maximum gradient to the first column",
    ),
    (
        "rattle/graph_math/src/lib.rt",
        "if op == 30 { return Some(if x < y",
        "if op == 30 { return Some(if y < x",
        "goal returns-then-op-eq30-clause-sound",
        "reversing a live comparison",
    ),
    (
        "rattle/graph_math/src/lib.rt",
        "return pointwise(33, g, y)",
        "return pointwise(33, g, x)",
        "goal returns-then-op-eq32-clause-sound",
        "using the data as a gate in the pullback",
    ),
    (
        "rattle/graph_math/src/lib.rt",
        "batched::plane(values, n, i)",
        "batched::plane(values, n, 0)",
        "goal loop-i-preserved",
        "summing the first row in place of every row",
    ),
    (
        "rattle/graph_math/src/lib.rt",
        "routing::split(x, y, g, true)",
        "routing::split(x, y, g, false)",
        "goal returns-then-op-eq22-clause-sound",
        "sending the concatenation prefix to the right operand",
    ),
    (
        "rattle/graph_math/src/lib.rt",
        "g.matmul(&y.transpose())",
        "g.matmul(&x.transpose())",
        "goal returns-then-op-eq4-clause-sound",
        "using the wrong transpose in a matrix product pullback",
    ),
    (
        "rattle/graph_math/src/lib.rt",
        "let Some(total) = repeated(&weighted)",
        "let Some(total) = repeated(g)",
        "goal returns-clause-sound",
        "omitting the probability weight in a softmax pullback",
    ),
    (
        "rattle/tape/src/lib.rt",
        "accumulate(next, node.b, dy)",
        "accumulate(next, node.a, dy)",
        "out' ≡ deposit known.in-Some-accumulate.field-0 known.fields_of-node.a known.in-Some-contribution.field-0",
        "sending both contributions to the left operand",
    ),
    (
        "rattle/tape/src/lib.rt",
        "slots[index] = total;",
        "slots[index] = delta;",
        "goal fails, where it asks for `out ≡ deposit known.args.slots",
        "losing a previous contribution at a shared node",
    ),
    (
        "rattle/optim_packet/src/lib.rt",
        "p.step(&g, &s)",
        "p.step(p.value(), &s)",
        "goal returns-clause-sound",
        "replacing the optimizer gradient with a parameter",
    ),
    (
        "rattle/graph_packet/src/lib.rt",
        "Node::apply_with_threads(threaded, nodes, op, i, j, m, n, flags)",
        "Node::apply_with_threads(threaded, nodes, op, j, i, m, n, flags)",
        "goal fails, where it asks for `z.1 ≡ known.element-value-3.value + known.element-value-4.value * 256`",
        "swapping the graph input indices",
    ),
    (
        "rattle/graph_packet/src/lib.rt",
        "if tail.len() != 0",
        "if tail.len() > 1",
        "goal returns-then-not-reverse-clause-sound",
        "accepting an extra byte after the last forward value",
    ),
    (
        "examples/graph/src/main.rt",
        "io::write_all(1, &out)",
        "io::write_all(2, &out)",
        "expected type `WritesOn 1",
        "writing gradients to the wrong stream",
    ),
    (
        "examples/graph_session/src/main.rt",
        "return graph_steps::dispatch_with_threads(threaded, packet);",
        "return graph_steps::dispatch_with_threads(threaded, packet.split_at(1).1);",
        "goal returns-then-packet-eq84-clause-sound",
        "dropping the first byte of a session training assignment",
    ),
    (
        "examples/graph_session/src/main.rt",
        "d != b'2'",
        "d != b'5'",
        "goal returns-clause-sound",
        "accepting a different session mode prefix",
    ),
    (
        "examples/graph_session/src/main.rt",
        "packet.split_at(4).1",
        "packet.split_at(3).1",
        "result.now ≡ drop 4 packet.now",
        "dropping three bytes of the four-byte parallel mode prefix",
    ),
    (
        "examples/graph_session/src/main.rt",
        "io::write_all(1, out)",
        "io::write_all(1, &header)",
        "rw (done.1, head.1, known.to_le_bytes-header.ensures.value",
        "repeating the session header instead of writing a checked response",
    ),
    (
        "rattle/tape/src/lib.rt",
        "if detached(node.op) || !x.active",
        "if node.op == 24 || !x.active",
        "goal returns-clause-sound",
        "leaking a gradient through a stopped edge",
    ),
    (
        "rattle/objective/src/lib.rt",
        "probabilities.sub(target)",
        "probabilities.add(target)",
        "goal returns-clause-sound",
        "adding instead of subtracting a categorical target",
    ),
    (
        "rattle/optim/src/lib.rt",
        "second / maybe(rule.correction2)",
        "second / maybe(rule.correction)",
        "goal returns-clause-sound",
        "using the first moment correction for the second",
    ),
    (
        "rattle/linalg/src/left.rt",
        "let val = a[t * k + row];",
        "let val = a[t * k];",
        "get_elem? known.args.a.now (known.args.t * known.args.k + known.args.row)",
        "read the first column for every weight gradient",
    ),
    (
        "rattle/dense/src/lib.rt",
        "x.transpose_matmul(&grad)",
        "x.transpose_matmul(x)",
        "goal returns-clause-sound",
        "using activations in place of the upstream gradient",
    ),
    (
        "rattle/dense_codec/src/lib.rt",
        "checkpoint::append_values(u, p.second().values())",
        "checkpoint::append_values(u, p.first().values())",
        "goal returns-clause-sound",
        "serializing the first moment twice",
    ),
    (
        "rattle/dense_codec/src/lib.rt",
        "pixel(j as u8)",
        "pixel(0)",
        "rw before.0 value",
        "fill every entry of the pixel table with the first value",
    ),
    (
        "rattle/classification/src/lib.rt",
        "if label == target { return Some(1); }",
        "if label != target { return Some(1); }",
        "goal returns-then-label-target-clause-sound",
        "scoring a wrong prediction as correct in a wide batch",
    ),
    (
        "examples/dense_net/wide_packet/src/lib.rt",
        "let index = lo as usize + hi as usize * 256;",
        "let index = lo as usize + hi as usize * 255;",
        "goal loop-i-preserved",
        "changing an index in wide-network training",
    ),
    (
        "examples/dense_net/src/main.rt",
        "io::write_all(1, &out)",
        "io::write_all(2, &out)",
        "expected type `WritesOn 1",
        "sending optimizer state to the wrong stream",
    ),
    (
        "examples/dense_verify/src/main.rt",
        "identical(expected.as_slice(), claim)",
        "identical(expected.as_slice(), expected.as_slice())",
        "goal returns-clause-sound",
        "accepting unchecked optimizer state",
    ),
    (
        "examples/dense_diff/src/main.rt",
        "Some(changes(&expected, claim))",
        "Some(changes(claim, claim))",
        "goal returns-clause-sound",
        "omitting optimizer differences",
    ),
    (
        "examples/dense_predict/src/main.rt",
        "io::write_all(1, &out)",
        "io::write_all(2, &out)",
        "expected type `WritesOn 1",
        "sending a wide prediction to the wrong stream",
    ),
    (
        "examples/indexed_verify_net/src/main.rt",
        "identical(expected.as_slice(), claim)",
        "identical(expected.as_slice(), expected.as_slice())",
        "goal returns-clause-sound",
        "accepting an indexed result without checking the claim",
    ),
    (
        "rattle/classification/src/lib.rt",
        "if xs[base + best] < xs[base + i]",
        "if xs[base + best] <= xs[base + i]",
        "grind_qf only known.if-xs-xs.branch",
        "choosing a later class on a tie",
    ),
    (
        "rattle/classification/src/lib.rt",
        "if predicted[i] == expected[i]",
        "if predicted[i] != expected[i]",
        "grind_qf only known.if-predicted-expected.branch",
        "counting errors as successes",
    ),
    (
        "examples/classify_net/src/main.rt",
        "out.push(count);",
        "out.push(0);",
        "goal returns-clause-sound",
        "emitting zero instead of the number correct",
    ),
    (
        "examples/classify_net/src/main.rt",
        "io::write_all(1, &out)",
        "io::write_all(2, &out)",
        "expected type `WritesOn 1",
        "sending predicted labels to the wrong stream",
    ),
    (
        "examples/permutation/epoch_order/src/lib.rt",
        "let ids = shuffle(rows, seed + i);",
        "let ids = shuffle(rows, seed);",
        "goal loop-i-preserved",
        "repeating the first epoch seed",
    ),
    (
        "examples/permutation/epoch_order/src/lib.rt",
        "if rows == 0 || count == 0 || count > 8192",
        "if rows < 2 || count == 0 || count > 8192",
        "goal returns-then-count-gt8192-clause-accepts",
        "rejecting a valid one-row shuffle",
    ),
    (
        "examples/indexed_fit/indexed_packet/src/lib.rt",
        "let index = lo as usize + hi as usize * 256;",
        "let index = lo as usize + hi as usize * 255;",
        "goal loop-i-preserved",
        "decoding the wrong high byte of a row index",
    ),
    (
        "examples/indexed_fit/src/main.rt",
        "io::write_all(1, &out)",
        "io::write_all(2, &out)",
        "expected type `WritesOn 1",
        "sending trained layers to the wrong stream",
    ),
    (
        "examples/linear_fit/src/main.rt",
        "start.fit(&x, &y, rate, steps)",
        "start.fit(&x, &y, rate, 0)",
        "goal returns-clause-sound",
        "skipping all assigned Linear updates",
    ),
    (
        "examples/linear_fit/src/main.rt",
        "checkpoint::decode_values(targets, rows * outputs)",
        "checkpoint::decode_values(features, rows * outputs)",
        "goal returns-clause-sound",
        "using the wrong targets in the Linear worker",
    ),
    (
        "examples/sequential_fit/diff_net/src/main.rt",
        "Some(changes(&expected, claim))",
        "Some(changes(claim, claim))",
        "goal returns-clause-sound",
        "comparing a proposed checkpoint to itself",
    ),
    (
        "rattle/momentum/src/lib.rt",
        "Self::build(layer, velocity, self.steps + 1, self.rate, self.beta)",
        "Self::build(layer, velocity, self.steps, self.rate, self.beta)",
        "goal returns-clause-accepts",
        "momentum step count did not advance",
    ),
    (
        "examples/momentum_fit/src/main.rt",
        "cold.layer().weight().values()[0] != 0.375",
        "cold.layer().weight().values()[0] != 0.5",
        "goal returns-then-values-ne",
        "velocity reset claimed the resumed answer",
    ),
    (
        "rattle/linalg/src/lib.rt",
        "xs[i] * ys[i]",
        "xs[i] * ys[0]",
        "lists.get_elem? known.args.ys.now known.loop-i.i",
        "wrong dot index",
    ),
    (
        "rattle/linalg/src/sparse.rt",
        "entries[used] = (t * n, val);",
        "entries[used] = (t * n, 0.0);",
        "set known.args.entries known.args.used (known.args.t * known.args.n, of_bits binary64 0)",
        "zero a retained coefficient",
    ),
    (
        "rattle/linalg/src/sparse.rt",
        "acc = acc + term;",
        "acc = acc + acc;",
        "known.mul-term.result` (expected) and the other has `known.loop-i.acc",
        "ignore a retained product",
    ),
    (
        "rattle/linalg/src/sparse.rt",
        "right = right + v;",
        "right = right + u;",
        "known.mul-v.result` (expected), right after `floats known.add-right.result",
        "use the first product for both sparse blocks",
    ),
    (
        "rattle/linalg/src/sparse.rt",
        "value.abs().to_bits() != 0",
        "value.abs().to_bits() != 1",
        "goal fails, where it asks for `sparse-nonzero-ensures-as-written",
        "skip the smallest subnormal instead of zero",
    ),
    (
        "rattle/linalg/src/lanes.rt",
        "acc = acc + p;",
        "acc = acc + acc;",
        "rw exact at known.add-acc.ensures.value",
        "missing SIMD products",
    ),
    (
        "rattle/linalg/specs/Lib.antt",
        "summed_bound = fin false 1 (pos 1012)",
        "summed_bound = fin false 1 (pos 1011)",
        "val (with_sign false x) ≤ val specs.summed_bound",
        "too small an accumulator bound",
    ),
    (
        "rattle/checkpoint/src/lib.rt",
        'b"BOROSLN1"',
        'b"BOROSLN2"',
        "goal returns-clause-accepts",
        "wrong checkpoint version",
    ),
    (
        "examples/products/src/main.rt",
        "let y = [3.0, 4.0];",
        "let y = [3.0];",
        "goal dot-d-requires-clause-lengths",
        "unequal input lengths",
    ),
    (
        "examples/products/src/main.rt",
        "z[1] != 17.0",
        "z[1] != 18.0",
        "goal returns-then-deref-ne",
        "wrong expected matrix entry",
    ),
    (
        "examples/regression/src/main.rt",
        "w[0] != 1.875",
        "w[0] != 1.5",
        "goal returns-then-deref-ne",
        "wrong trained weight",
    ),
    (
        "rattle/boros/src/lib.rt",
        "if self.cols != other.rows { return None; }",
        "if self.cols == other.rows { return None; }",
        "goal matmul_lanes-xs-requires-clause-shape",
        "reversed Tensor shape guard",
    ),
    (
        "examples/workflow/src/main.rt",
        "loss != 0.009765625",
        "loss != 0.0390625",
        "goal returns-then-loss-ne-2",
        "incorrect loss after resuming through Linear",
    ),
    (
        "examples/replay/src/main.rt",
        "if start.check_transition(&x, &y, 0.125, 1, &bytes)",
        "if start.check_transition(&x, &y, 0.234375, 1, &bytes)",
        "goal returns-then-check_transition",
        "incorrect rejection of an equivalent training schedule",
    ),
    (
        "rattle/backward/src/lib.rt",
        "if 0.0 < value { grad }",
        "if 0.0 <= value { grad }",
        "result ≡ specs.select value grad",
        "wrong ReLU slope at zero",
    ),
    (
        "rattle/parallel/src/rows.rt",
        "out.extend_from_slice(&suffix);",
        "out.extend_from_slice(&suffix); out.as_mut_slice().reverse();",
        "goal fails, where it asks for `rows-paired-ensures-value",
        "reverse the assembled product after joining row slices",
    ),
    (
        "rattle/parallel/src/lib.rt",
        "Some((fitted_left, fitted_right))",
        "Some((fitted_right, fitted_left))",
        "goal returns-clause-accepts",
        "swapped threaded fit outcomes",
    ),
    (
        "rattle/sequential/src/lib.rt",
        "out.as_mut_slice().reverse();",
        "out.as_mut_slice().reverse(); out.as_mut_slice().reverse();",
        "goal returns-clause-accepts",
        "reversed layer order after backpropagation",
    ),
    (
        "examples/sequential_fit/net_packet/src/lib.rt",
        "if !sequential::check_transition(layers, &batches, tail)",
        "batches.as_mut_slice().reverse(); if !sequential::check_transition(layers, &batches, tail)",
        "goal returns-clause-sound",
        "reversed input batch order during network replay",
    ),
    (
        "examples/sequential_fit/net_packet/src/lib.rt",
        "return Some(sequential::to_bytes(&updated));",
        "return Some(sequential::to_bytes(layers));",
        "goal returns-then-training-clause-sound",
        "outputting the untrained layers",
    ),
    (
        "examples/sequential_fit/train_net/src/main.rt",
        "io::write_all(1, &out)",
        "io::write_all(2, &out)",
        "WritesOn 2 known.deref-then-count-eq0.result.now",
        "sending trained layers to the wrong file descriptor",
    ),
    (
        "rattle/sequential/src/lib.rt",
        "if raw.len() != 0 { return None; }",
        "if raw.len() != 0 { return Some(prefix); }",
        "goal returns-then-len-ne0-clause-valid",
        "accepting trailing model bytes",
    ),
    (
        "examples/sequential_fit/predict_net/src/main.rt",
        "let values = prediction.values();",
        "let values = x.values();",
        "out ≡ pack (output",
        "echoing features instead of the inferred scores",
    ),
    (
        "verify/src/main.rt",
        "copy_chunk_at(packet, 8);",
        "copy_chunk_at(packet, 0);",
        "goal returns-clause-sound",
        "reading the learning rate from the packet header",
    ),
]


def sample(program):
    if program == "examples/graph_session":
        raw = sample("examples/graph")
        job = sample("examples/graph_train")
        claim = output("examples/graph_train")
        report = struct.pack("<4sI", b"DGT1", len(claim)) + claim + job
        return b"".join(struct.pack("<Q", len(p)) + p for p in (raw, job, report, raw)) + bytes(8)
    if program == "examples/graph_train":
        # Two steps on p*p with p = 3 and learning rate 1/4.
        header = struct.pack("<4sHHBBdHHd", b"GTR1", 1, 2, 0, 0, -1., 1, 1, 3)
        graph = struct.pack("<HBB4H", 1, 3, 0, 0, 0, 1, 1)
        rule = struct.pack("<HH8d", 1, 1, .25, 1, 0, 0, 1e-8, 0, 1, 1)
        return header + (graph + rule)*2
    if program == "examples/graph":
        # x = 3, z = x*x and dz = -2. Both edges contribute to dx.
        header = struct.pack("<4sHBB", b"GRF1", 2, 1, 0)
        value = struct.pack("<BB4Hd", 0, 3, 0, 0, 1, 1, 3)
        return header + value + struct.pack("<BB4Hd", 3, 1, 0, 0, 1, 1, -2)
    if program == "examples/dense_diff":
        claim = bytearray(output("examples/dense_net"))
        claim[8] ^= 1
        return struct.pack("<4sI", b"DIF2", len(claim)) + claim + sample("examples/dense_net")
    if program == "examples/dense_verify":
        claim = output("examples/dense_net")
        return struct.pack("<4sI", b"DVR2", len(claim)) + claim + sample("examples/dense_net")
    if program == "examples/dense_net":
        start = struct.pack("<4s4B4H", b"DTR2", 1, 1, 0, 1, 1, 1, 1, 1)
        # One white pixel, target 3, weight 1, zero bias and zero velocity.
        layer = struct.pack("<HH4dBd", 1, 1, 1.0, 0.0, 0.0, 0.0, 255, 3.0)
        return start + layer + struct.pack("<H8dH", 1, 0.125, 1, 0.9, 0, 1e-8, 0, 1, 1, 0)
    if program == "examples/dense_predict":
        start = struct.pack("<4s4B2H", b"DPR2", 1, 0, 1, 0, 1, 1)
        # A large pair of equal logits still normalizes to exactly one half.
        return start + struct.pack("<HH5d", 1, 2, 0, 0, 1000, 1000, 1)
    if program == "examples/indexed_verify_net":
        claim = output("examples/indexed_fit")
        return struct.pack("<4sI", b"IVR1", len(claim)) + claim + sample("examples/indexed_fit")
    if program == "examples/classify_net":
        # Two classes, three rows. The zero row ties and must choose column zero.
        header = struct.pack("<4s4B", b"CLS1", 1, 3, 1, 3)
        layer = b"BOROSLN1\x01\x02" + struct.pack("<4d", 1.0, -1.0, 0.0, 0.0)
        return header + bytes([0, 1, 1]) + struct.pack("<3d", 2.0, -2.0, 0.0) + layer
    if program == "examples/permutation":
        return struct.pack("<4sHHI", b"PRM1", 5, 2, 1709)
    if program == "examples/indexed_fit":
        header = struct.pack("<4sBBHHBB", b"IDX1", 1, 0, 1, 1, 1, 1)
        layer = b"BOROSLN1\x01\x01" + struct.pack("<dd", 1.0, 0.0)
        data = struct.pack("<2d", 1.0, 3.0)
        return header + layer + data + struct.pack("<BBdH", 1, 0, 0.125, 0)
    if program == "examples/linear_fit":
        return b"LIN1" + sample("verify")[4:-26]
    if program == "examples/sequential_fit/predict_net":
        header = struct.pack("<4s4B", b"PRD1", 1, 2, 1, 0)
        layer = b"BOROSLN1\x01\x01" + struct.pack("<dd", 3.0, 1.0)
        return header + struct.pack("<dd", -1.0, 2.0) + layer
    if program == "examples/sequential_fit/diff_net":
        claim = b"BOROSLN1\x01\x01" + struct.pack("<dd", 1.5, 0.5)
        altered = claim[:-8] + b"\x01" + claim[-7:]
        return struct.pack("<4sI", b"DIF1", len(claim)) + altered + sample("examples/sequential_fit/train_net")
    if program in ("examples/sequential_fit/verify_net", "examples/sequential_fit/train_net"):
        start = b"BOROSLN1\x01\x01" + struct.pack("<dd", 1.0, 0.0)
        batch = struct.pack("<4B3d", 1, 1, 1, 0, 0.125, 1.0, 3.0)
        finish = b"BOROSLN1\x01\x01" + struct.pack("<dd", 1.5, 0.5)
        if program.endswith("/train_net"):
            return struct.pack("<4sBBH", b"FIT1", 1, 0, 1) + start + batch
        return struct.pack("<4sBBH", b"SEQ1", 1, 0, 1) + start + batch + finish
    if program == "verify":
        # A literal request independent of the user-facing packet writer.
        layer = b"BOROSLN1\x01\x01"
        return (
            struct.pack("<4sBBBBd", b"SGD1", 2, 1, 1, 4, 0.125)
            + layer + bytes(16)
            + struct.pack("<4d", 1, -1, 3, -1)
            + layer + struct.pack("<dd", 1.875, 0.9375)
        )
    return b""


def output(program):
    if program == "examples/graph_session":
        raw = output("examples/graph")
        result = output("examples/graph_train")
        return b"".join(struct.pack("<Q", len(p)) + p for p in (raw, result, bytes(len(result)), raw))
    if program == "examples/graph_train":
        return struct.pack("<3d", 9, 2.25, .75)
    if program == "examples/graph":
        return struct.pack("<3d", 3, -12, 9)
    if program == "examples/dense_diff":
        return bytes(8) + b"\x01" + bytes(23)
    if program == "examples/dense_net":
        return struct.pack("<4d", 1.5, -4, 0.5, -4)
    if program == "examples/dense_predict":
        return struct.pack("<2d", 0.5, 0.5)
    if program == "examples/classify_net":
        return bytes([0, 1, 0, 2])
    if program == "examples/permutation":
        return struct.pack("<10H", 1, 0, 2, 3, 4, 2, 4, 3, 1, 0)
    if program == "examples/linear_fit":
        return sample("verify")[-26:]
    if program == "examples/sequential_fit/diff_net":
        return bytes(18) + b"\x01" + bytes(7)
    if program == "examples/sequential_fit/predict_net":
        return struct.pack("<dd", -2.0, 7.0)
    if program in ("examples/sequential_fit/train_net", "examples/indexed_fit"):
        return b"BOROSLN1\x01\x01" + struct.pack("<dd", 1.5, 0.5)
    return b""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(rattle, work, artifacts):
    tree = work / "src"
    tree.mkdir()
    for name in (".bazelversion", "MODULE.bazel", "MODULE.bazel.lock"):
        shutil.copyfile(ROOT / name, tree / name)
    for folder in sorted(LIBRARIES + PROGRAMS, key=lambda name: len(Path(name).parts)):
        # Some examples contain additional, separately named Bazel targets.
        if not (tree / folder).exists():
            shutil.copytree(ROOT / folder, tree / folder)
    (tree / "third_party").mkdir()
    (tree / "third_party/rattle").symlink_to(rattle / "rattle", target_is_directory=True)
    bazel = ["bazel", "--ignore_all_rc_files", "--batch", f"--output_base={work / 'base'}"]
    pinned = "bazel " + (tree / ".bazelversion").read_text().strip()
    version = subprocess.check_output(["bazel", "--version"], text=True, cwd=tree).strip()
    if version != pinned:
        raise RuntimeError(f"Expected {pinned}, found {version}")
    print(f"Checking proofs with {version} and a fresh output base", flush=True)
    build = bazel + ["build", "--jobs=1", "--lockfile_mode=error", "--color=no"]
    build += ["//" + name for name in LIBRARIES + PROGRAMS]

    def positive():
        subprocess.run(build, cwd=tree, check=True)
        hashes = {}
        for program in PROGRAMS:
            target = Path(program).name
            path = tree / "bazel-bin" / program / target
            verdict = path.with_suffix(".verdict")
            if (
                not verdict.is_file()
                or verdict.stat().st_size == 0
                or digest(path) != digest(verdict)
            ):
                raise RuntimeError(f"{target} does not match the verdict executable")
            if path.with_suffix(".verdict.axioms").exists():
                raise RuntimeError(f"Unexpected axiom list for {target}")
            actual = subprocess.check_output([str(path)], cwd=work, input=sample(program), timeout=30)
            if actual != output(program):
                raise RuntimeError(f"Unexpected output from {target}")
            hashes[target] = digest(path)
            if target in ("verify", "verify_net", "train_net", "predict_net", "diff_net",
                          "momentum_fit", "linear_fit", "indexed_fit", "indexed_verify_net",
                          "permutation", "classify_net", "dense_net", "dense_verify",
                          "dense_diff", "dense_predict", "graph", "graph_session", "graph_train"):
                pinned = (ROOT / program / "verdict.sha256").read_text().strip()
                if hashes[target] != pinned:
                    raise RuntimeError(f"Review the new verdict before updating the {target} pin")
            print(f"Verdict executable {target} returned 0, SHA-256 {hashes[target]}", flush=True)
        return hashes

    before = positive()
    for filename, good, bad, expected, label in CONTROLS:
        path = tree / filename
        source = path.read_text()
        if source.count(good) != 1:
            raise RuntimeError(f"Update the negative control for {label}")
        try:
            path.write_text(source.replace(good, bad))
            run = subprocess.run(
                build, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            if (
                run.returncode == 0
                or expected not in run.stdout
                or "Checking the theorem" not in run.stdout
            ):
                print(run.stdout[-6000:])
                raise RuntimeError(f"Expected theorem failure for {label} with {expected!r}")
            print(f"Rejected {label} as expected", flush=True)
        finally:
            path.write_text(source)
    if positive() != before:
        raise RuntimeError("Restored source changed the executable hash")
    if artifacts:
        for program in PROGRAMS:
            target = Path(program).name
            shutil.copy2(tree / "bazel-bin" / program / target, artifacts / target)
        report = {
            "target": "x86_64-linux",
            "bazel": version,
            "rattle_revision": (ROOT / "RATTLE_REVISION").read_text().strip(),
            "compiler_sha256": digest(rattle / "rattle/build/rattle"),
            "libraries": LIBRARIES,
            "verdict_executables_sha256": before,
            "exit_code": 0,
            "restored_hashes_match": True,
            "negative_controls": [
                {"file": path, "mutation": label, "matched": matched}
                for path, _, _, matched, label in CONTROLS
            ],
        }
        (artifacts / "proofs.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rattle", type=Path)
    parser.add_argument(
        "--artifacts", type=Path, help="New directory for proof-enabled executables"
    )
    args = parser.parse_args()
    os.environ["BOROS_STRICT_TOOLCHAIN"] = "1"
    rattle = args.rattle.resolve()
    subprocess.run(["sh", str(ROOT / "scripts/check-rattle.sh"), str(rattle)], check=True)
    if args.artifacts:
        args.artifacts.mkdir()
    with tempfile.TemporaryDirectory(prefix="boros-proof-") as scratch:
        check(rattle, Path(scratch), args.artifacts)


if __name__ == "__main__":
    main()
