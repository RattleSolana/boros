# SPDX-License-Identifier: Apache-2.0
"""Signed output-column assignments with independent replay and an external head."""

from dataclasses import dataclass
from pathlib import Path
import secrets
import struct

from verify.packet import BOUND, Batch, layer, read, size, zeros
from .execution import join, shard, train
from .records import decode_record, digest, encode, fields, require, unhex, unique_write
from .signing import authenticate, key_id, sign

MAX_ROUNDS = 64
MAX_HISTORY = 16 << 20


def bounded(value, low, high):
    # JSON true and false are not protocol integers.
    require(type(value) is int and low <= value <= high, f"expected integer in {low}..{high}")


def data_id(batch):
    header = b"Boros/Batch/v1\0" + bytes([batch.rows, batch.inputs, batch.outputs])
    return digest(header + batch.features + batch.targets)


def check_workers(workers, outputs):
    require(type(workers) is list and 1 <= len(workers) <= outputs,
            "choose 1 to OUTPUTS distinct workers")
    for worker in workers:
        unhex(worker, 32)
    require(len(set(workers)) == len(workers), "duplicate worker public key")


@dataclass(frozen=True)
class Assignment:
    record: dict
    batch: Batch
    initial: bytes
    rate: float

    @property
    def spec(self):
        return self.record["body"]

    @property
    def identifier(self):
        return digest(encode(self.record))

    @classmethod
    def open(cls, record, owner, data):
        spec = authenticate(record, "assignment", owner)
        fields(spec, "format", "owner", "run", "nonce", "parent", "round", "completed",
               "data", "inputs", "outputs", "rows", "rate", "steps", "initial", "workers")
        require(spec["format"] == "BPLAN1" and spec["owner"] == owner, "wrong plan or owner")
        unhex(spec["run"], 16)
        unhex(spec["nonce"], 16)
        if spec["parent"] is not None:
            unhex(spec["parent"], 32)
        bounded(spec["round"], 1, MAX_ROUNDS)
        bounded(spec["completed"], 0, MAX_ROUNDS * 255)
        bounded(spec["steps"], 1, 255)
        for field in ("rows", "inputs", "outputs"):
            bounded(spec[field], 1, 64)
        k, n = spec["inputs"], spec["outputs"]
        batch = data if isinstance(data, Batch) else Batch.from_csv(data, n)
        require((batch.rows, batch.inputs, batch.outputs) == (spec["rows"], k, n) and
                spec["data"] == data_id(batch), "batch differs from signed assignment")
        check_workers(spec["workers"], n)
        rate, = struct.unpack("<d", unhex(spec["rate"], 8))
        require(0 <= rate <= BOUND, "invalid rate")
        start = layer(unhex(spec["initial"], size(k, n)), k, n)
        if spec["round"] == 1:
            require(spec["completed"] == 0 and spec["parent"] is None and start == zeros(k, n),
                    "expected a zero initial model and no parent")
        else:
            require(spec["parent"] is not None and spec["completed"] > 0, "missing history")
        return cls(record, batch, start, rate)

    def partition(self, slot):
        count = len(self.spec["workers"])
        bounded(slot, 0, count - 1)
        return shard(self.batch, self.initial, slot, count)

    def work(self, key, worker):
        require(key_id(key) in self.spec["workers"], "worker has no assignment")
        slot = self.spec["workers"].index(key_id(key))
        data, start = self.partition(slot)
        result, build = train(worker, data, start, self.spec["steps"], self.rate)
        return sign(key, "result", {
            "format": "BREPLY1", "plan": self.identifier, "slot": slot,
            "build": build, "result": result.hex(),
        })

    def check_result(self, record, verifier):
        # The slot only selects a key from the authenticated assignment.
        fields(record, "body", "signature")
        fields(record["body"], "format", "plan", "slot", "build", "result")
        slot = record["body"]["slot"]
        data, start = self.partition(slot)
        claim = authenticate(record, "result", self.spec["workers"][slot])
        require(claim["format"] == "BREPLY1" and claim["plan"] == self.identifier,
                "result for another assignment")
        unhex(claim["build"], 32)
        result = unhex(claim["result"], size(data.inputs, data.outputs))
        verifier.replay(data, start, result, self.spec["steps"], self.rate)
        return slot, result


class History:
    """Replay from zero. A trusted digest distinguishes the selected branch and tip."""

    def __init__(self, owner, batch):
        self.owner = owner
        self.batch = batch
        self.rounds = []
        self.completed = 0
        self.output = zeros(batch.inputs, batch.outputs)
        self.run = None
        self.head = None

    def assign(self, key, workers, rate, steps):
        require(key_id(key) == self.owner, "expected the coordinator signing key")
        spec = {
            "format": "BPLAN1", "owner": self.owner, "run": self.run or secrets.token_hex(16),
            "nonce": secrets.token_hex(16), "parent": self.head, "round": len(self.rounds) + 1,
            "completed": self.completed, "data": data_id(self.batch),
            "rows": self.batch.rows, "inputs": self.batch.inputs, "outputs": self.batch.outputs,
            "rate": struct.pack("<d", rate).hex(), "steps": steps,
            "initial": self.output.hex(), "workers": workers,
        }
        return Assignment.open(sign(key, "assignment", spec), self.owner, self.batch)

    def check_parent(self, assignment):
        spec = assignment.spec
        require(spec["owner"] == self.owner and assignment.batch == self.batch,
                "coordinator or batch changed")
        require(spec["parent"] == self.head and spec["round"] == len(self.rounds) + 1 and
                spec["completed"] == self.completed and assignment.initial == self.output and
                (self.run is None or spec["run"] == self.run), "wrong prior checkpoint or run")

    def combine(self, assignment, replies, verifier):
        self.check_parent(assignment)
        count = len(assignment.spec["workers"])
        require(type(replies) is list and len(replies) == count, "one result per worker required")
        ordered = [None] * count
        parts = [None] * count
        for record in replies:
            slot, result = assignment.check_result(record, verifier)
            require(ordered[slot] is None, "duplicate result")
            ordered[slot], parts[slot] = record, result
        merged = join(self.batch, parts)
        # Do not assume the host's partitioning and reassembly were correct.
        # Check the complete original problem with the independently built verifier.
        steps = assignment.spec["steps"]
        verifier.replay(self.batch, self.output, merged, steps, assignment.rate)
        self.rounds.append({"plan": assignment.record, "replies": ordered})
        self.run = assignment.spec["run"]
        self.completed += steps
        self.output = merged
        self.head = digest(self.bytes())

    def bytes(self):
        return encode({"format": "BRUN1", "rounds": self.rounds})

    def save(self, path):
        data = self.bytes()
        require(self.head == digest(data) and len(data) <= MAX_HISTORY, "invalid run size or head")
        unique_write(Path(path), data)

    @classmethod
    def replay(cls, checkpoint, expected, owner, data, verifier):
        unhex(expected, 32)
        raw = read(checkpoint, MAX_HISTORY)
        require(digest(raw) == expected, "checkpoint differs from the pinned head")
        record = decode_record(raw)
        fields(record, "format", "rounds")
        rounds = record["rounds"]
        require(record["format"] == "BRUN1" and type(rounds) is list and
                1 <= len(rounds) <= MAX_ROUNDS, "invalid run format or round count")
        history = None
        for entry in rounds:
            fields(entry, "plan", "replies")
            plan = Assignment.open(entry["plan"], owner, data)
            if history is None:
                data = plan.batch
                history = cls(owner, plan.batch)
            history.combine(plan, entry["replies"], verifier)
        require(history.head == expected, "expected canonical worker order")
        return history
