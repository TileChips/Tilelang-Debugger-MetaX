"""Persist and classify synchronized MACA result snapshots."""

import hashlib
import math
from pathlib import Path

from ..analysis import save
from ..numerics import FLOATS
from ..protocols.dtypes import UNIFIED_WIDTH
from .compare import scan
from .tensors import shape_count


def write_snapshot(path, *, shape, dtype, raw):
    path.write_bytes(raw)
    metadata = dict(file=path.name, shape=shape, dtype=dtype, sha256=hashlib.sha256(raw).hexdigest())
    save(path.with_suffix(".json"), metadata)
    return metadata


def read_snapshot(folder, metadata):
    name = metadata["file"]
    if Path(name).name != name:
        raise ValueError("snapshot filename must be relative to the capture directory")
    raw = (folder / name).read_bytes()
    width = max(1, UNIFIED_WIDTH[metadata["dtype"]] // 8)
    if len(raw) != shape_count(metadata["shape"]) * width:
        raise ValueError(f"{name}: snapshot is incomplete")
    if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
        raise ValueError(f"{name}: snapshot digest differs")
    return dict(shape=metadata["shape"], dtype=metadata["dtype"], raw=raw)


def compare_output(actual, expected):
    if actual["dtype"] not in FLOATS or actual["dtype"] != expected["dtype"]:
        raise ValueError("classification requires matching floating-point dtypes")
    if any(not math.isfinite(value) for value in expected["values"]):
        raise ValueError("classification requires a finite reference")
    events = []

    def emit(row):
        row["dtype"] = actual["dtype"]
        row["threshold"] = 0.0
        if row["reason"] == "tolerance_exceeded":
            row.update(bug_type="finite_deviation")
        else:
            subtype = {"NaN": "nan", "+Inf": "posinf", "-Inf": "neginf"}[row["actual"]]
            row.update(bug_type="nonfinite", subtype=subtype)
        events.append(row)

    summary = scan(actual, expected, atol=0, rtol=0, emit=emit)
    summary.pop("preview")
    return summary, events
