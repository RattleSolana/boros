#!/usr/bin/env python3
"""Check that the published timing record and its plot fail closed on changed evidence."""

import copy
import json
import unittest

from plot import draw
from validate import HERE, references, validate


class TimingEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = references()
        cls.record = json.loads((HERE / "results.json").read_text())

    def test_report_and_chart(self):
        validate(self.record, self.expected)
        self.assertEqual(draw(self.record), (HERE / "speedup.svg").read_text())

    def test_rejections(self):
        first_cpu = self.record["host"]["cpus"][0]
        edits = [
            (("source_sha256", "rattle/parallel/src/lib.rt"), "0" * 64),
            (("verdict_sha256",), "0" * 64),
            (("host", "cpus", 1), first_cpu),
            (("method", "rate"), 0.25),
            (("trials", 0, 1), 3),
            (("trials", 0, 7), 0),
            (("trials", 0, 8), 1),
            (("trials", 0, 9), "0" * 64),
            (("summary", 0, "speedup"), 20.0),
            (("trials",), self.record["trials"][:-1]),
        ]
        for path, value in edits:
            with self.subTest(path=path):
                altered = copy.deepcopy(self.record)
                container = altered
                for key in path[:-1]:
                    container = container[key]
                container[path[-1]] = value
                with self.assertRaises(ValueError):
                    validate(altered, self.expected)


if __name__ == "__main__":
    unittest.main()
