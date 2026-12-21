#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check immutable MNIST records and recalculate medians without ML dependencies."""

from copy import deepcopy
import json

from measure import HERE, NAMES, ROOT, report, require, sequence, sha

# Manifest covers versions, processor, inputs, programs, sources and outputs.
# Samples also cover the measured order within each balanced round.
RECORDS = {
    "tiled": ("0e628562a62e6b84ebd05859f6786ea813bd7b43017d90428fad62f1d4611865",
              "b561d83824971c0b513a9bf73c7bdb9bddad9723b9e4025e4b7d40e67cc08be4"),
    "tiled_fresh": ("20b28511a597e11b728b116042881007ae2660652bb936e99ca56ad06392ca6a",
                    "1f6eb17cadede33000f6d87040a3934577911d1fd428b74da9f97cda737d15c1"),
    "stream": ("654fbfe4eaa102a7e5d9b564433f309bcbe730748d45bb472dbd6c1ffc0798fe",
               "d0168d9e07dd4ca7bb32ce1c01c412d8c5f87f719ef45b6826082699a0aee6fa"),
    "stream_fresh": ("1c3d168bd059d989e84bed8db7c3d85c8dd1705b57835995bd785762395e4d7b",
                     "2f008b11b4ed9b67e6b692e353da274dde8e61e707467684428d447ffd58fdf7"),
    "baseline": ("c5d99f762e3b869003ea396b098629431df2d8eb397e976228c647ebd343ce60",
                 "debbd1f4b359448eee70e826b62b6cd712bc3e7cfe2eed2935e2281f58e2bd42"),
    "compact": ("5224fda6be25e982a01580cdfabbb150d44ecebda5ae5a9b399b5926b6474da3",
                "288ea8c34136c64cc4c6f3190e09e88ee82faf1b5c8112b04c13cfb57f10dcb5"),
    "prepared": ("8dd31cb519d26d7eeb84e4fb9e7ebc18c792f7d945273e5d708976d97ea3684f",
                 "70fbffedb225f4b968c2e6459b66421f518adc51cb4dc66ba8d69eb5614b32cd"),
}


def audit(name, record):
    meta, samples = RECORDS[name]
    manifest = {k: v for k, v in record.items() if k != "rounds"}
    require(sha(json.dumps(manifest, sort_keys=True).encode()) == meta, "changed manifest")
    for path, digest in record["sources"].items():
        if path == "benchmark/mnist/measure.py" and name in ("compact", "baseline"):
            # The original driver in 7dd8012 predates the --reuse option.
            require(digest == "75e3bb83ab8aa82f76651fe7411250bebda10e10a74c5f530124f7fe1692bb0f",
                    "historical driver changed")
        elif path == "benchmark/mnist/measure.py" and name in ("prepared", "tiled", "tiled_fresh"):
            # The next driver also identifies the version and transport module.
            require(digest == "516539b424fb6994b2304e13ceeef85be8007a81b2a330d48eab181c435d771c",
                    "prepared-data driver changed")
        elif path.startswith("benchmark/mnist/"):
            require(sha((ROOT/path).read_bytes()) == digest, "measurement code changed")
    rounds = record["rounds"]
    require(len(rounds) == 10, "expected ten balanced rounds")
    for i, row in enumerate(rounds):
        require(list(row) == sequence(i), "method order changed")
        require(all(type(n) is int and n > 0 for n in row.values()), "invalid time")
    require(sha(json.dumps(rounds).encode()) == samples, "changed sample")
    require(set(record["output_sha256"]) == set(NAMES), "missing output")
    require(record["output_sha256"]["boros"] == record["output_sha256"]["boros_packet"],
            "API and packet disagree")
    require(max(record["max_absolute_error"].values()) < 1e-10, "parameter difference too large")


def main():
    baseline = json.loads((HERE / "baseline.json").read_bytes())
    rebuilt = json.loads((HERE / "tiled.json").read_bytes())
    for name in RECORDS:
        record = json.loads((HERE / f"{name}.json").read_bytes())
        audit(name, record)
        for key in ("packet_sha256", "output_sha256", "files", "max_absolute_error", "candle", "torch", "cpu", "rustc"):
            require(record[key] == baseline[key], f"{key} changed between comparisons")
        # The same locked Candle sources were rebuilt for the newer measurements.
        control = baseline if name in ("baseline", "compact", "prepared") else rebuilt
        for key in ("candle_sha256", "logical_cpu"):
            require(record[key] == control[key], f"{key} changed within the measurement series")
        if name.startswith("stream"):
            require(record["threads"] == 1 and "boros/_transport.py" in record["sources"],
                    "missing transfer provenance")
        require(record.get("prepared_dataset", False) == (name in ("prepared", "tiled", "stream")),
                "wrong timing scope")
        print(name)
        report(record)
        for path, value in (
            (("programs", "dense_net"), "0"*64),
            (("max_absolute_error", "torch"), 0),
            (("output_sha256", "candle"), "0"*64),
            (("files", "initial.f64"), "0"*64),
            (("rounds", 0, "boros"), 1),
            (("rounds", 1, "torch"), False),
            (("rounds", 2, "candle"), -1),
            (("rounds", 3), dict(reversed(list(record["rounds"][3].items())))),
        ):
            changed = deepcopy(record)
            item = changed
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            try:
                audit(name, changed)
            except ValueError:
                continue
            raise AssertionError(f"accepted altered record at {path}")


if __name__ == "__main__":
    main()
