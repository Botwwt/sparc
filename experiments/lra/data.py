"""Dataset specifications and the memory-mapped LRA split format."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Task:
    length: int
    classes: int
    vocabulary: int
    counts: tuple[int, int, int]
    updates: int
    micro_batch: int
    validation_interval: int


TASKS = {
    "image": Task(1024, 10, 0, (45000, 5000, 10000), 20000, 4, 500),
    "listops": Task(2000, 10, 16, (96000, 2000, 2000), 20000, 4, 500),
    "text": Task(4000, 2, 256, (22500, 2500, 25000), 5000, 32, 250),
    "retrieval": Task(4000, 2, 256, (147086, 18090, 17437), 5000, 32, 250),
    "pathfinder": Task(1024, 2, 0, (160000, 20000, 20000), 20000, 4, 500),
}
SPLITS = ("train", "validation", "test")
DEFAULT_DATA = Path("data/lra")


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def layout(task, count):
    shape = (count, 2) if task == "retrieval" else (count,)
    return {
        "inputs": ("uint8", (*shape, TASKS[task].length)),
        "lengths": ("uint16", shape),
        "labels": ("int16", (count,)),
    }


def write_split(directory, task, split, records):
    """Materialize a stream without holding the full Retrieval corpus in RAM."""
    spec = TASKS[task]
    count = spec.counts[SPLITS.index(split)]
    fields = layout(task, count)
    arrays = {
        key: np.memmap(
            directory / f"{split}_{key}.bin", dtype=dtype, mode="w+", shape=shape
        )
        for key, (dtype, shape) in fields.items()
    }
    n = 0
    for inputs, lengths, label in records:
        if n >= count or not 0 <= label < spec.classes:
            raise ValueError(f"Unexpected {split} record {n}")
        if (
            np.shape(inputs) != fields["inputs"][1][1:]
            or np.shape(lengths) != fields["lengths"][1][1:]
        ):
            raise ValueError(f"Malformed {split} record {n}")
        if np.any(np.asarray(lengths) < 1) or np.any(np.asarray(lengths) > spec.length):
            raise ValueError(f"Invalid {split} sequence length")
        arrays["inputs"][n], arrays["lengths"][n], arrays["labels"][n] = (
            inputs,
            lengths,
            label,
        )
        n += 1
    if n != count:
        raise ValueError(f"Expected {count} {split} examples, got {n}")
    arrays.clear()
    meta = {"examples": count}
    for key, (dtype, shape) in fields.items():
        path = directory / f"{split}_{key}.bin"
        meta[key] = {
            "path": path.name,
            "shape": shape,
            "dtype": dtype,
            "sha256": digest(path),
        }
    return meta


class Dataset:
    def __init__(self, root, task):
        self.task = task
        self.directory = root / task
        manifest = self.directory / "TASK.json"
        self.fingerprint = digest(manifest)
        self.meta = json.loads(manifest.read_text(encoding="utf8"))
        spec = TASKS[task]
        if (
            self.meta["task"],
            self.meta["classes"],
            self.meta["sequence_length"],
            self.meta.get("vocabulary_size", 0),
        ) != (task, spec.classes, spec.length, spec.vocabulary):
            raise ValueError(f"Incompatible manifest {manifest}")

    def open(self, split):
        # Check content only when a split is requested. Training never reads test examples.
        count = TASKS[self.task].counts[SPLITS.index(split)]
        meta = self.meta["splits"][split]
        arrays = {}
        for name, (dtype, shape) in layout(self.task, count).items():
            path = self.directory / f"{split}_{name}.bin"
            if (
                path.stat().st_size != np.prod(shape) * np.dtype(dtype).itemsize
                or digest(path) != meta[name]["sha256"]
            ):
                raise ValueError(f"Corrupt data file {path}")
            arrays[name] = np.memmap(path, dtype=dtype, mode="r", shape=shape)
        return arrays


def batch(arrays, indices):
    return {
        key: np.asarray(a[indices], dtype=np.uint8 if key == "inputs" else np.int32)
        for key, a in arrays.items()
    }
