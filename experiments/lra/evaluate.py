"""Evaluate the validation-selected checkpoint after the complete update budget."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import numpy as np
import optax
from flax import serialization

from .data import DEFAULT_DATA, TASKS, Dataset, batch
from .model import Classifier


@partial(jax.jit, static_argnums=0)
def _score(model, params, b):
    logits = model.apply({"params": params}, b["inputs"], b["lengths"])
    losses = optax.softmax_cross_entropy_with_integer_labels(logits, b["labels"])
    return losses, logits.argmax(-1) == b["labels"]


def metrics(model, params, arrays, size):
    count = len(arrays["labels"])
    loss, correct = 0.0, 0
    for start in range(0, count, size):
        indices = np.arange(start, min(start + size, count))
        n = len(indices)
        indices = np.pad(indices, (0, size - n), mode="edge")
        losses, hits = _score(model, params, batch(arrays, indices))
        loss += float(np.asarray(losses)[:n].sum())
        correct += int(np.asarray(hits)[:n].sum())
    if not np.isfinite(loss):
        raise FloatingPointError("Nonfinite evaluation loss")
    return {"loss": loss / count, "accuracy": correct / count, "count": count}


def evaluate(root, task, run, split="test"):
    dataset = Dataset(root, task)
    best = serialization.msgpack_restore((run / "best.msgpack").read_bytes())
    config = best["config"]
    if config["task"] != task or config["dataset"] != dataset.fingerprint:
        raise ValueError("The selected model and dataset do not match")
    model = Classifier(task, config["width"], config["layers"])
    result = metrics(model, best["params"], dataset.open(split), config["micro_batch"])
    return dict(task=task, split=split, selected_step=best["selected"], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    args = parser.parse_args()
    with jax.default_matmul_precision("highest"):
        result = evaluate(args.data_dir, args.task, args.run_dir, args.split)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
