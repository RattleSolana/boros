# SPDX-License-Identifier: Apache-2.0
"""Local, bounded preprocessing for the Boros project starter."""

from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime
import io
import math
import random

from boros_run.records import digest, encode, fields, read, require

_MAX_ROWS = 65_535
_MAX_CELLS = 1_000_000
_MAX_LABELS = 64


def _read(path):
    raw = read(path, 16 << 20)
    try:
        table = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(table, [])
        require(1 <= len(header) <= 256 and len(header) == len(set(header)),
                "expected a header with 1 to 256 unique columns")
        require(all(0 < len(k) <= 128 and k == k.strip() and k.isprintable() for k in header),
                "expected nonempty column names without outer whitespace or control characters")
        rows = []
        for i, row in enumerate(table, 1):
            require(i <= _MAX_ROWS and i * len(header) <= _MAX_CELLS, "starter CSV exceeds table limits")
            require(len(row) == len(header), f"wrong number of fields in record {i}")
            rows.append(row)
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("expected a UTF-8 CSV with a header and valid quoting") from exc
    require(rows, "expected at least one data row")
    return header, rows, digest(raw)


def _number(s):
    try:
        x = float(s)
    except (OverflowError, ValueError):
        return None
    return x if abs(x) <= 1e30 else None


def inspect(path, names):
    header, rows, _ = _read(path)
    columns = []
    for i, key in enumerate(header):
        values = [r[i] for r in rows if r[i].strip()]
        columns.append({"column": i+1, "missing": len(rows)-len(values), "distinct": len(set(values)),
                        "numeric": sum(_number(v) is not None for v in values),
                        **({"name": key} if names else {})})
    return {"rows": len(rows), "columns": columns}


def demo():
    return {"source": "circle", "task": "classification", "features": ["x", "y"],
            "target": "region", "group": None, "time": None}


def _circle():
    # Sample distinct integer grid points without using a downloaded dataset.
    rows = []
    for point in random.Random(184).sample(range(2001**2), 1000):
        i, j = divmod(point, 2001)
        x, y = i - 1000, j - 1000
        rows.append([str(x/1000), str(y/1000), "inside" if x*x+y*y <= 800**2 else "outside"])
    return ["x", "y", "region"], rows, digest(encode(rows))


def _indices(header, columns):
    require(columns and all(isinstance(c, str) and c in header for c in columns),
            "expected selected column names from the CSV header")
    require(len(set(columns)) == len(columns), "features, target and split column must be distinct")
    return [header.index(k) for k in columns]


def _numeric(row, columns, record):
    result = []
    for i in columns:
        n = _number(row[i])
        require(n is not None, f"expected a finite number within ±1e30 at record {record}, column {i+1}")
        result.append(n)
    return result


def _times(keys):
    if all(_number(s) is not None for s in keys):
        return [float(s) for s in keys]
    try:
        dates = [datetime.fromisoformat(s) for s in keys]
    except ValueError as exc:
        raise ValueError("use numeric times or ISO dates and timestamps") from exc
    require(len({t.tzinfo is None for t in dates}) == 1, "use consistent time zones")
    return dates


def _split(x, header, rows, recipe):
    column = recipe["group"] or recipe["time"]
    if column is not None:
        keys = [r[header.index(column)] for r in rows]
        require(all(k.strip() and k.strip() == k for k in keys),
                "split keys must be nonempty without outer whitespace")
        if recipe["time"] is not None:
            keys = _times(keys)
    else:
        # Even if a CSV repeats a feature vector, keep its copies on one side.
        keys = [tuple(v) for v in x]
    counts = Counter(keys)
    order = list(counts)
    require(len(order) >= 2, "need at least two distinct split groups")
    if recipe["time"] is not None:
        order.sort()
        method = "chronological"
    else:
        random.Random(308).shuffle(order)
        method = "group" if recipe["group"] is not None else "feature vector"
    holdout = set()
    remaining = (len(rows)+4)//5
    for key in reversed(order[1:]):
        holdout.add(key)
        remaining -= counts[key]
        if remaining <= 0:
            break
    train, test = [], []
    for i, key in enumerate(keys):
        (test if key in holdout else train).append(i)
    require(len(train) >= 2, "too few training rows after splitting")
    return train, test, method


def _stats(values):
    avg = math.fsum(values) / len(values)
    sd = math.sqrt(math.fsum((v-avg)**2 for v in values) / len(values))
    return [avg, sd if min(values) != max(values) else 0.0]


def scale(row, stats):
    return [(v-center)/sd if sd else 0.0
            for v, (center, sd) in zip(row, stats, strict=True)]


@dataclass
class Split:
    x: list
    y: list
    held_out: list
    truth: list
    transform: dict
    method: str
    data_sha256: str
    warnings: list

    @property
    def labels(self):
        return self.transform["labels"]


def prepare(recipe, path):
    fields(recipe, "source", "task", "features", "target", "group", "time")
    if recipe["source"] == "circle":
        require(recipe == demo() and path is None, "the circle demo takes no external data")
        header, rows, data_hash = _circle()
    else:
        require(recipe["source"] == "csv" and path is not None, "pass the original CSV with --csv")
        header, rows, data_hash = _read(path)
    require(recipe["task"] in ("classification", "regression"), "unknown task")
    features = recipe["features"]
    require(type(features) is list and 1 <= len(features) <= 64, "select 1 to 64 numeric features")
    split = [recipe[k] for k in ("group", "time") if recipe[k] is not None]
    require(len(split) <= 1, "select either a group column or a time column")
    cols = _indices(header, features + [recipe["target"]] + split)
    x = [_numeric(row, cols[:len(features)], i) for i, row in enumerate(rows, 1)]
    target = cols[len(features)]
    train, test, method = _split(x, header, rows, recipe)
    stats = [_stats([x[i][j] for i in train]) for j in range(len(features))]
    require(any(s for _, s in stats), "the selected inputs are constant in training")
    warnings = []
    if any(s == 0 for _, s in stats):
        warnings.append("Constant training features were mapped to zero.")
    if len(test) < 30:
        warnings.append("Small holdout. The score may be unstable.")
    if recipe["task"] == "classification":
        values = [r[target] for r in rows]
        require(all(0 < len(s) <= 256 and s.strip() == s and s.isprintable() for s in values),
                "class labels must be nonempty, printable and free of outer whitespace")
        labels = sorted({values[i] for i in train})
        require(2 <= len(labels) <= _MAX_LABELS, "need 2 to 64 classes in training")
        indices = {v: i for i, v in enumerate(labels)}
        require(all(values[i] in indices for i in test), "the holdout contains an unseen class")
        if len({values[i] for i in test}) < len(labels):
            warnings.append("Some classes are absent from the holdout.")
        y = [indices[values[i]] for i in train]
        truth = [values[i] for i in test]
        output = None
    else:
        labels = []
        values = [_numeric(r, [target], i)[0] for i, r in enumerate(rows, 1)]
        output = _stats([values[i] for i in train])
        require(output[1], "the regression target is constant in training")
        y = [[(values[i]-output[0])/output[1]] for i in train]
        truth = [values[i] for i in test]
    for j in range(len(features)):
        require(not all(x[i][j] == _number(rows[i][target]) for i in train),
                f"possible target leakage at column {cols[j]+1}, copied target in training")
    transform = {"inputs": stats, "output": output, "labels": labels}
    return Split([scale(x[i], stats) for i in train], y, [scale(x[i], stats) for i in test],
                 truth, transform, method, data_hash, warnings)


def new_rows(path, recipe, transform):
    header, rows, _ = _read(path)
    cols = _indices(header, recipe["features"])
    require(len(cols) == len(header), "prediction CSV must contain exactly the named features")
    return [scale(_numeric(row, cols, i), transform["inputs"]) for i, row in enumerate(rows, 1)]


def decode(raw, transform):
    if transform["labels"]:
        return [transform["labels"][i] for i in raw]
    center, scale = transform["output"]
    return [center + scale*row[0] for row in raw]
