"""Prepare LRA from verified source archives, or generate the synthetic tasks."""

import argparse
import json
import pickle
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .data import DEFAULT_DATA, SPLITS, TASKS, digest, write_split
from .listops import listops

CIFAR = "https://ossci-datasets.s3.amazonaws.com/cifar-10-python.tar.gz"
IMDB = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
AAN = (
    "https://huggingface.co/datasets/OpenNLPLab/lra/resolve/"
    "6cb133c44f406da743661488df9e977b87d98775/data/aan"
)
AAN_HASHES = {
    "train": "0858d52d62320fa1aa07c2defb3124b86a5a6e1e5292a847f130356ea39d81d9",
    "eval": "53f7008370276e26b7f1c2f74b187de76f1c6edd089d978ace7b946918fd259c",
    "test": "fef3c879f83d3e5173331dacbdd9a812a6d2af245396a1365dcb3e4b249831c9",
}


def fetch(cache, url, checksum):
    target = cache / url.rsplit("/", 1)[1]
    algorithm = "sha256" if len(checksum) == 64 else "md5"
    if target.is_file():
        if digest(target, algorithm) != checksum:
            raise ValueError(f"Incorrect checksum for cached {target}")
        return target
    print(f"Downloading {target.name}", flush=True)
    tmp = target.with_suffix(".part")
    with urlopen(url, timeout=120) as stream, tmp.open("wb") as output:
        shutil.copyfileobj(stream, output, length=2**20)
    if digest(tmp, algorithm) != checksum:
        raise ValueError(f"Incorrect checksum for downloaded {target.name}")
    tmp.replace(target)
    return target


class _CifarReader(pickle.Unpickler):
    """Only allow the NumPy constructors in the verified Python release."""

    def find_class(self, module, name):
        if (module, name) not in {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("_codecs", "encode"),
        }:
            raise pickle.UnpicklingError(f"Unexpected CIFAR object {module}.{name}")
        return super().find_class(module, name)


def grayscale(data):
    r, g, b = data.reshape(-1, 3, 1024).astype(np.float32).transpose(1, 0, 2)
    return np.rint(0.299 * r + 0.587 * g + 0.114 * b).clip(0, 255).astype(np.uint8)


def image(cache):
    path = fetch(
        cache, CIFAR, "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
    )
    with tarfile.open(path, "r:gz") as archive:

        def records(names):
            for name in names:
                with archive.extractfile("cifar-10-batches-py/" + name) as stream:
                    data = _CifarReader(stream, encoding="bytes").load()
                for pixels, label in zip(grayscale(data[b"data"]), data[b"labels"]):
                    yield pixels, 1024, label

        train = records(f"data_batch_{i}" for i in range(1, 6))
        yield "train", (next(train) for _ in range(45000))
        yield "validation", train
        yield "test", records(["test_batch"])


def byte_sequence(raw):
    values = np.zeros(4000, np.uint8)
    n = min(len(raw), len(values))
    values[:n] = np.frombuffer(raw[:n], np.uint8)
    return values, max(n, 1)


def text(cache):
    path = fetch(cache, IMDB, "7c2ac02c03563afcf9b574c7e56c153a")
    reviews = {"train": [], "test": []}
    # Read the compressed archive in a single pass, then order by class and name.
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            parts = entry.name.split("/")
            if (
                entry.isfile()
                and len(parts) == 4
                and parts[0] == "aclImdb"
                and parts[1] in reviews
                and parts[2] in ("neg", "pos")
                and parts[3].endswith(".txt")
            ):
                with archive.extractfile(entry) as stream:
                    reviews[parts[1]].append(
                        (int(parts[2] == "pos"), parts[3], stream.read(4000))
                    )
    train = sorted(reviews["train"])
    order = np.random.default_rng(42).permutation(len(train))
    train = [train[i] for i in order]
    for split, items in zip(
        SPLITS, (train[:22500], train[22500:], sorted(reviews["test"]))
    ):
        yield split, ((*byte_sequence(raw), label) for label, _, raw in items)


def pairs(path):
    with path.open("rb") as stream:
        for line in stream:
            label, _, _, first, second = line.rstrip(b"\r\n").split(b"\t", 4)
            x, m = byte_sequence(first)
            y, n = byte_sequence(second)
            yield np.stack((x, y)), (m, n), int(label)


def retrieval(cache):
    for split, (name, checksum) in zip(SPLITS, AAN_HASHES.items()):
        source = fetch(cache, f"{AAN}/new_aan_pairs.{name}.tsv", checksum)
        yield split, pairs(source)


def prepare(root, task, splits):
    target = root / task
    if target.exists():
        raise FileExistsError(f"{target} already exists. Choose a fresh --data-dir.")
    spec = TASKS[task]
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as stage:
        folder = Path(stage) / task
        folder.mkdir()
        meta = {
            "task": task,
            "sequence_length": spec.length,
            "classes": spec.classes,
            "vocabulary_size": spec.vocabulary,
            "splits": {},
        }
        for split, rows in splits:
            print(f"Preparing {task} {split}", flush=True)
            meta["splits"][split] = write_split(folder, task, split, rows)
        if set(meta["splits"]) != set(SPLITS):
            raise ValueError("Incomplete dataset")
        (folder / "TASK.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        folder.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--generator", type=Path, help="Pathfinder generator checkout")
    parser.add_argument(
        "--workers", type=int, default=1, help="Pathfinder generator processes"
    )
    args = parser.parse_args()
    cache = args.data_dir / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    if args.task == "listops":
        splits = listops()
    elif args.task == "pathfinder":
        from .pathfinder import pathfinder

        if not args.generator:
            parser.error("--generator is required for Pathfinder")
        splits = pathfinder(cache, args.generator.resolve(), args.workers)
    else:
        splits = {"image": image, "text": text, "retrieval": retrieval}[args.task](
            cache
        )
    prepare(args.data_dir, args.task, splits)


if __name__ == "__main__":
    main()
