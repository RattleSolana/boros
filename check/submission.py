#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check exact signed checkpoint extensions using the real Rattle programs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boros import Sequential, load, submission
from boros_run import signing
from boros_run.records import decode_record, digest, encode, require

X = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0]]
Y = [0, 1, 1, 0, 1]


def reject(test, message, errors=(ValueError,)):
    try:
        test()
    except errors as exc:
        require(message in str(exc), f"wrong rejection: {exc}")
        return
    raise AssertionError(f"expected {message!r}")


def exercise(tmp):
    owner, worker = tmp / "owner", tmp / "worker"
    signing.generate(owner)
    signing.generate(worker)
    trusted, key = owner / "public.hex", worker / "public.hex"
    secret = signing.private_key(worker)
    initial = Sequential(2, 4, 2, classifier=True)
    before = initial.fit(X, Y, epochs=3, lr=.0625, batch_size=2)
    parent = tmp / "before.bnet"
    pin = before.save(parent, sign_with=owner)
    settings = dict(epochs=2, lr=.03125, shuffle_seed=123, batch_size=3)
    request = dict(expect=pin, owner=trusted, context=digest(b"task 1"), **settings)
    folder = tmp / "submission"
    head = submission.submit(parent, iter(X), iter(Y), out=folder, sign_with=worker, **request)
    receipt = folder / "submission.json"
    proposal = folder / "candidate.bnet"
    require({receipt, proposal} == set(folder.iterdir()), "unexpected files")
    checkpoint, link = proposal.read_bytes(), receipt.read_bytes()
    require(head == digest(checkpoint), "wrong head")
    child = load(proposal, owner=key, expect=head)
    require(child == before.fit(X, Y, **settings) and child.verify(X, Y), "changed continuation")

    def confirm(source=parent, x=X, y=Y, **change):
        options = dict(request, worker=key, submission=folder)
        options.update(change)
        return submission.verify(source, x, y, **options)

    require(confirm(x=iter(X), y=iter(Y)) == head, "replay failed")
    reject(lambda: submission.submit(parent, X, Y, out=folder, sign_with=worker, **request),
           "File exists", (FileExistsError,))
    require(proposal.read_bytes() == checkpoint and receipt.read_bytes() == link, "overwrote files")
    reject(lambda: confirm(worker=trusted), "invalid submission signature")
    reject(lambda: confirm(owner=key), "invalid network signature")
    reject(lambda: confirm(expect=head), "pinned head")
    reject(lambda: confirm(y=Y[::-1]), "ordered training data")
    reject(lambda: confirm(context="short"), "encoded bytes")
    for change in (dict(context=None), dict(context=digest(b"task 2")), dict(epochs=1),
                   dict(shuffle_seed=None), dict(lr=.0625), dict(batch_size=4)):
        reject(lambda: confirm(**change), "training settings")

    # Identical parameters and history signed by a different party give a
    # different parent file. A valid receipt for the original must not transfer.
    sibling = tmp / "sibling.bnet"
    alternate = before.save(sibling, sign_with=worker)
    require(pin != alternate, "test needs different parent digests")
    reject(lambda: confirm(sibling, owner=key, expect=alternate), "expected parent")

    receipt.write_bytes(link+link)
    reject(confirm, "Extra data")
    receipt.write_bytes(link)
    proposal.write_bytes(checkpoint+b" ")
    reject(confirm, "pinned head")
    proposal.write_bytes(checkpoint)

    def sign_again(body, changes=None, signer=secret):
        data = encode(signing.sign(signer, "network", body))
        proposal.write_bytes(data)
        statement = dict(decode_record(link)["body"], candidate=digest(data))
        if changes:
            statement.update(changes)
        receipt.write_bytes(encode(signing.sign(secret, "submission", statement)))

    original = decode_record(checkpoint)["body"]
    sign_again(original, signer=signing.private_key(owner))
    reject(confirm, "invalid network signature")
    sign_again(original, {"unknown": 1})
    reject(confirm, "training settings")
    sign_again(dict(original, seed=54321))
    reject(confirm, "model settings")
    sign_again(dict(original, data="00"*32))
    reject(confirm, "different training data")
    sign_again(before.fit(X, Y, epochs=2)._description())
    reject(confirm, "schedule")
    changed = bytearray.fromhex(original["parameters"])
    changed[-8] ^= 1
    sign_again(dict(original, parameters=changed.hex()))
    reject(confirm, "verify_net rejected")

    # Even a child that is itself correct does not establish the parent.
    bad = before._description()
    raw = bytearray.fromhex(bad["parameters"])
    raw[-8] ^= 1
    bad["parameters"] = raw.hex()
    false = tmp / "false.bnet"
    false.write_bytes(encode(signing.sign(signing.private_key(owner), "network", bad)))
    wrong = digest(false.read_bytes())
    sign_again(original, {"parent": wrong})
    reject(lambda: confirm(false, expect=wrong), "verify_net rejected")
    failed = tmp / "failed"
    reject(lambda: submission.submit(false, X, Y, out=failed, expect=wrong, owner=trusted,
                                      sign_with=worker), "verify_net rejected")
    require(not failed.exists(), "published a continuation of an invalid parent")
    print("Signed parent links, agreed schedule, context, data and two signed one-bit errors passed")

    for index, base in enumerate((initial, before)):
        source = tmp / f"plain{index}.bnet"
        target = tmp / f"plain{index}"
        root = base.save(source)
        value = submission.submit(source, X, Y, out=target, expect=root, sign_with=worker)
        checked = submission.verify(source, X, Y, submission=target, expect=root, worker=key)
        item = load(target / "candidate.bnet", owner=key, expect=checked)
        require(value == checked and item == base.fit(X, Y), "default continuation changed")
        if base.schedule:
            require(len(item.schedule) == 1 and item.epochs == 4, "phase merge changed")
        record = decode_record((target / "submission.json").read_bytes())
        record["body"]["epochs"] = True
        (target / "submission.json").write_bytes(
            encode(signing.sign(secret, "submission", record["body"])))
        reject(lambda: submission.verify(source, X, Y, submission=target, expect=root, worker=key),
               "training settings")
    # IEEE negative zero and positive zero compare equal in Python. Require
    # the exact agreed schedule even when training produces identical weights.
    zero = tmp / "zero"
    submission.submit(parent, X, Y, out=zero, expect=pin, owner=trusted, sign_with=worker, lr=0.)
    zero_model = zero / "candidate.bnet"
    zero_receipt = zero / "submission.json"
    body = decode_record(zero_model.read_bytes())["body"]
    require(body["phases"][-1]["lr"] == "0000000000000000", "expected positive zero")
    body["phases"][-1]["lr"] = "0000000000000080"
    zero_model.write_bytes(encode(signing.sign(secret, "network", body)))
    claim = decode_record(zero_receipt.read_bytes())["body"]
    claim["candidate"] = digest(zero_model.read_bytes())
    zero_receipt.write_bytes(encode(signing.sign(secret, "submission", claim)))
    reject(lambda: submission.verify(parent, X, Y, expect=pin, owner=trusted,
                                     submission=zero, worker=key, lr=0.), "schedule")
    print("Pinned unsigned starts, merged phases, exact integers and signed zero passed")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="boros-submission-") as temp:
        exercise(Path(temp))
