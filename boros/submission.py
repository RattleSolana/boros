# SPDX-License-Identifier: Apache-2.0
"""Sign and check one continuation of an independently pinned network checkpoint."""

from pathlib import Path

from boros_run.records import digest, encode, load_record, require, unhex, unique_write
from . import runtime
from .data import csv_training, merge
from .network import Sequential, _INHERIT, _signature_tools


def _inputs(parent, expect, owner, x, y):
    unhex(expect, 32)
    model = Sequential.load(parent, owner=owner, expect=expect)
    if y is None:
        require(isinstance(x, (str, Path)), "provide x and y or a training CSV path")
        x, y = csv_training(Path(x), model.widths[-1], model.classifier)
    return model, x, y


def _agreement(parent, expect, context, worker, epochs, lr, batch_size, shuffle_seed):
    if context is not None:
        unhex(context, 32)
    phase = parent._phase(epochs, lr, batch_size, shuffle_seed)
    return phase, {
        "format": "BOROSSUB1", "parent": expect, "worker": worker, "context": context,
        "epochs": phase.epochs, "lr": phase.lr.hex(), "batch": phase.batch_size,
        "shuffle": phase.shuffle_seed,
    }


def submit(parent, x, y=None, *, out, expect, sign_with, owner=None, context=None,
           epochs=1, lr=None, batch_size=None, shuffle_seed=_INHERIT):
    """Replay the parent, continue training and write a signed submission to a new directory.

    Pass x and y or a single training CSV path. Return the SHA-256 of
    candidate.bnet. The optional context is the digest of
    an agreed application record, for example a unique round ID and rules.
    """
    directory = Path(out)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"File exists: {directory}")
    tools = _signature_tools()
    key = tools.private_key(sign_with)
    original, x, y = _inputs(parent, expect, owner, x, y)
    phase, agreement = _agreement(original, expect, context, tools.key_id(key),
                                  epochs, lr, batch_size, shuffle_seed)
    child = original.fit(x, y, epochs=phase.epochs, lr=phase.lr,
                         batch_size=phase.batch_size, shuffle_seed=phase.shuffle_seed)
    # Only a successful fit can reach the signing step. Sign the ordinary
    # BOROSNET1 checkpoint and the separate parent link with the very same key.
    checkpoint = encode(tools.sign(key, "network", child._description()))
    head = digest(checkpoint)
    receipt = tools.sign(key, "submission", dict(agreement, candidate=head))
    directory.mkdir(mode=0o700)
    unique_write(directory / "candidate.bnet", checkpoint)
    # A receiver must see both files. Publish this record last.
    unique_write(directory / "submission.json", encode(receipt))
    return head


def verify(parent, x, y=None, *, submission, expect, worker, owner=None, context=None,
           epochs=1, lr=None, batch_size=None, shuffle_seed=_INHERIT):
    """Return a candidate's digest only after checking both signatures and the exact update.

    Pass x and y or a single training CSV path.
    Supply the authoritative parent digest, worker public key, continuation
    settings and optional context independently of the submitted files.
    """
    tools = _signature_tools()
    original, x, y = _inputs(parent, expect, owner, x, y)
    identity = tools.public_id(worker)
    phase, expected = _agreement(original, expect, context, identity,
                                 epochs, lr, batch_size, shuffle_seed)
    directory = Path(submission)
    record = load_record(directory / "submission.json", limit=4096)
    body = tools.authenticate(record, "submission", identity)
    require(type(body) is dict, "invalid submission")
    head = body.get("candidate")
    unhex(head, 32)
    # Comparing canonical bytes distinguishes true from 1 and false from 0.
    require(encode(body) == encode(dict(expected, candidate=head)),
            "submission differs from the expected parent, context or training settings")
    candidate = Sequential._load(directory / "candidate.bnet", identity, head)
    data = original._dataset(x, y)
    require((candidate.widths, candidate.classifier, candidate.seed, candidate.scale) ==
            (original.widths, original.classifier, original.seed, original.scale),
            "candidate model settings differ from the parent")
    require(candidate._state.count == data.count and candidate._state.dataset == data.digest,
            "candidate belongs to different training data")
    phases = merge(original.schedule, phase)
    # Python numeric equality alone cannot distinguish -0.0 and +0.0.
    require(phases == candidate.schedule and
            all(p.lr.hex() == q.lr.hex() for p, q in zip(phases, candidate.schedule, strict=True)),
            "candidate schedule does not extend the parent as requested")
    if original.schedule:
        original._replay(data)
    else:
        original.verify()
    runtime.execute(original.parameters, original.widths, data, (phase,), original.epochs,
                    claim=candidate.parameters)
    return head
