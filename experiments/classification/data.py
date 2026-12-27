"""Convert local benchmark files to a common, pickle-free sequence archive."""

import gzip
import struct
from pathlib import Path

import numpy as np

# Official examples per split, sequence length and number of classes.
TASKS = {
    "FordA": (3601, 1320, 500, 2),
    "StarLightCurves": (1000, 8236, 1024, 3),
    "UWaveGestureLibraryAll": (896, 3582, 945, 8),
    "PermutedMNIST": (60000, 10000, 784, 10),
    "SequentialCIFAR10Gray": (50000, 10000, 1024, 10),
}


def read_ucr(directory, name, split):
    """Read a label-first UCR TSV or a univariate, untimestamped .ts file."""
    stem = directory / f"{name}_{split}"
    if stem.with_suffix(".tsv").is_file():
        rows = np.loadtxt(stem.with_suffix(".tsv"), delimiter="\t", ndmin=2)
        return rows[:, 1:], rows[:, 0]

    series, labels = [], []
    with stem.with_suffix(".ts").open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip().lower() == "@data":
                break
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values, label = line.split(":")
            series.append(np.asarray(values.split(","), dtype=np.float32))
            labels.append(float(label))
    return np.stack(series), np.asarray(labels)


def read_mnist(directory, split):
    prefix = "train" if split == "TRAIN" else "t10k"

    def read(suffix, header_size):
        path = directory / f"{prefix}-{suffix}-ubyte"
        if path.exists():
            data = path.read_bytes()
        else:
            with gzip.open(path.with_suffix(".gz"), "rb") as handle:
                data = handle.read()
        header = struct.unpack_from(f">{header_size}I", data)
        return header, np.frombuffer(data, np.uint8, offset=4 * header_size)

    images, x = read("images-idx3", 4)
    labels, y = read("labels-idx1", 2)
    if images != (2051, len(y), 28, 28) or labels != (2049, len(y)):
        raise ValueError("Invalid MNIST IDX headers or incompatible image/label counts")
    return x.reshape(len(y), 784), y


def grayscale(rgb):
    """Match the rounded integer luminance transform of PIL Image.convert('L')."""
    r, g, b = np.moveaxis(rgb.astype(np.int32), -1, 0)
    return ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16).astype(np.uint8)


def read_cifar(directory, split):
    names = (
        [f"data_batch_{i}" for i in range(1, 6)] if split == "TRAIN" else ["test_batch"]
    )
    rows = []
    for name in names:
        records = np.fromfile(directory / f"{name}.bin", dtype=np.uint8).reshape(
            -1, 3073
        )
        rgb = records[:, 1:].reshape(-1, 3, 1024).transpose(0, 2, 1)
        rows.append((grayscale(rgb), records[:, 0].copy()))
    return tuple(np.concatenate(parts) for parts in zip(*rows))


def raw_split(source, task, split):
    if task == "PermutedMNIST":
        x, y = read_mnist(source, split)
        # This order is fixed across examples, splits and training seeds.
        return x[:, np.random.default_rng(1729).permutation(784)], y
    if task == "SequentialCIFAR10Gray":
        return read_cifar(source, split)
    return read_ucr(source, task, split)


def prepare(task: str, source: Path, data: Path):
    """Store unnormalized arrays. Only the training process fits the scalar z-score."""
    if source.is_file() and source.suffix == ".npz":
        # The research archive already contains permuted/grayscale sequences.
        with np.load(source, allow_pickle=False) as raw:
            x, y, t, q = (raw[k] for k in ("X", "Y", "T", "Q"))
    else:
        x, y = raw_split(source, task, "TRAIN")
        t, q = raw_split(source, task, "TEST")
    x, t = np.asarray(x, np.float32), np.asarray(t, np.float32)
    train, test, length, classes = TASKS[task]
    if x.shape != (train, length) or t.shape != (test, length):
        raise ValueError(
            f"{task} expects TRAIN {(train, length)} and TEST {(test, length)}"
        )
    if (
        y.shape != (train,)
        or q.shape != (test,)
        or not all(np.isfinite(a).all() for a in (x, y, t, q))
    ):
        raise ValueError("Expected finite sequences with one numeric label per example")
    labels, y = np.unique(y, return_inverse=True)
    if len(labels) != classes or not np.isin(q, labels).all():
        raise ValueError("Unexpected TRAIN classes or unseen TEST label")
    data.parent.mkdir(parents=True, exist_ok=True)
    with data.open("xb") as handle:
        np.savez(
            handle,
            task=task,
            X=x,
            Y=y.astype(np.int32),
            T=t,
            Q=np.searchsorted(labels, q).astype(np.int32),
            labels=labels,
        )
    return {
        "task": task,
        "train": train,
        "test": test,
        "length": length,
        "labels": labels.tolist(),
    }


def load_split(data, *, training, stats=None):
    """Load only the requested split, indexing the NPZ lazily."""
    with np.load(data, allow_pickle=False) as archive:
        task = str(archive["task"].item())
        x = archive["X" if training else "T"].astype(np.float32, copy=False)
        y = archive["Y" if training else "Q"]
    train, test, length, classes = TASKS[task]
    count = train if training else test
    if x.shape != (count, length) or y.shape != (count,) or y.dtype.kind not in "iu":
        raise ValueError(f"Unexpected shapes or label type for {task}")
    if y.min() < 0 or y.max() >= classes:
        raise ValueError("Label out of range")
    if training:
        stats = {
            "mean": float(x.mean(dtype=np.float64)),
            "std": float(x.std(dtype=np.float64)),
        }
    if stats is None or not np.isfinite(stats["std"]) or stats["std"] <= 0:
        raise ValueError("Finite, nonzero TRAIN variance required")
    x -= stats["mean"]
    x /= stats["std"]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite standardized sequence")
    return task, x[..., None], y.astype(np.int32), stats
