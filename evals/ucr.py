"""Minimal TSV example with replacement sampling. For paper runs use experiments.classification."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from sparc import BPTTConfig, SPARCSequenceClassifier, create_bptt_state
from sparc.training.bptt import classification_update


def load_ucr(directory: Path):
    """Use the training split for both the class vocabulary and the scalar z-score."""

    def read(split):
        path = directory / f"{directory.name}_{split}.tsv"
        rows = np.loadtxt(path, delimiter="\t", comments=None, ndmin=2)
        if not len(rows) or rows.shape[1] < 2 or not np.isfinite(rows).all():
            raise ValueError(f"{path} must contain finite labels and samples")
        return rows[:, 1:], rows[:, 0]

    train, train_labels = read("TRAIN")
    test, test_labels = read("TEST")
    if train.shape[1] != test.shape[1]:
        raise ValueError("TRAIN and TEST must have equal sequence lengths")
    classes, train_y = np.unique(train_labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("TRAIN must contain at least two classes")
    if not np.isin(test_labels, classes).all():
        raise ValueError("TEST contains labels absent from TRAIN")
    test_y = np.searchsorted(classes, test_labels)

    mean, std = train.mean(), train.std()
    if not np.isfinite(std) or std == 0:
        raise ValueError("TRAIN must have finite, nonzero sample variance")

    def standardize(x):
        values = ((x - mean) / std).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("standardized inputs must be finite in float32")
        return values[..., None]

    return standardize(train), train_y.astype(np.int32), standardize(test), test_y


def run(data, *, seed, width, batch_size, steps):
    train_x, train_y, test_x, test_y = data
    model = SPARCSequenceClassifier(
        class_count=int(train_y.max()) + 1,
        model_width=width,
        modes=width,
        layer_count=4,
        dropout_rate=0.1,
        training=True,
    )
    inference = model.clone(training=False)
    init_key, dropout_key = jax.random.split(jax.random.PRNGKey(seed))
    params = inference.init(init_key, train_x[:1, :1])["params"]
    config = BPTTConfig(
        learning_rate=1.95e-3,
        recurrent_learning_rate_scale=0.25,
        minimum_learning_rate=1e-6,
        warmup_steps=steps // 10,
        total_steps=steps,
        weight_decay=0.05,
    )
    state = create_bptt_state(model, params, config)
    update = jax.jit(classification_update)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        indices = rng.integers(len(train_x), size=batch_size)
        key = jax.random.fold_in(dropout_key, step)
        state, loss, _ = update(state, train_x[indices], train_y[indices], key)

    predict = jax.jit(inference.apply)
    correct = 0
    for start in range(0, len(test_x), batch_size):
        batch = slice(start, start + batch_size)
        scores = np.asarray(predict({"params": state.params}, test_x[batch]))
        if not np.isfinite(scores).all():
            raise FloatingPointError("nonfinite test predictions")
        correct += np.count_nonzero(scores.argmax(axis=1) == test_y[batch])
    return {"last_batch_loss": float(loss), "test_accuracy": correct / len(test_y)}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "directory", type=Path, help="folder with NAME_{TRAIN,TEST}.tsv"
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--width", type=int, default=64, help="layer width and mode count"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="sequences per batch"
    )
    parser.add_argument("--steps", type=int, default=20_000, help="training updates")
    options = vars(parser.parse_args())
    directory = options.pop("directory").resolve()
    if not 0 <= options["seed"] < 2**32:
        parser.error("--seed must be an unsigned 32-bit integer")
    if min(options["width"], options["batch_size"], options["steps"]) < 1:
        parser.error("--width, --batch-size and --steps must be positive")
    try:
        data = load_ucr(directory)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    metrics = run(data, **options)
    print(
        json.dumps({"dataset": directory.name, **options, **metrics}, allow_nan=False)
    )


if __name__ == "__main__":
    main()
