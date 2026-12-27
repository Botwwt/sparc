"""Train a full-sequence SPARC classifier and select by validation accuracy."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization, traverse_util

from .data import DEFAULT_DATA, TASKS, Dataset, batch
from .evaluate import metrics
from .model import Classifier


@dataclass(frozen=True)
class Config:
    task: str
    updates: int
    micro_batch: int
    validation_interval: int
    seed: int = 42
    batch_size: int = 32
    width: int = 256
    layers: int = 4
    warmup: int = 1000


def optimizer(params, config):
    schedule = optax.warmup_cosine_decay_schedule(
        1e-6, 1e-3, config.warmup, config.updates, 1e-6
    )

    def role(path, _):
        return (
            "recurrent"
            if "core" in path and path[-1] not in {"C_re", "C_im", "D"}
            else "regular"
        )

    transforms = {
        "regular": optax.adamw(schedule, weight_decay=0.05),
        "recurrent": optax.adamw(lambda t: 0.25 * schedule(t), weight_decay=0.0),
    }
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(transforms, traverse_util.path_aware_map(role, params)),
    )


def make_step(model, tx, config):
    micro = config.micro_batch
    steps = config.batch_size // micro

    def loss(params, b, key):
        logits = model.apply(
            {"params": params},
            b["inputs"],
            b["lengths"],
            deterministic=False,
            rngs={"dropout": key},
        )
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, b["labels"]
        ).mean()

    @jax.jit
    def update(params, state, b, key):
        parts = jax.tree.map(lambda a: a.reshape(steps, micro, *a.shape[1:]), b)

        def accumulate(carry, part):
            grads, total = carry
            value, grad = jax.value_and_grad(loss)(params, *part)
            return (jax.tree.map(jnp.add, grads, grad), total + value), None

        initial = (jax.tree.map(jnp.zeros_like, params), jnp.array(0.0))
        (grads, total), _ = jax.lax.scan(
            accumulate, initial, (parts, jax.random.split(key, steps))
        )
        grads = jax.tree.map(lambda a: a / steps, grads)
        changes, state = tx.update(grads, state, params)
        return (
            optax.apply_updates(params, changes),
            state,
            total / steps,
            optax.global_norm(grads),
        )

    return update


def batches(count, config, start):
    """Reconstruct the exact epoch and offset from the number of completed updates."""
    epoch, offset = divmod(start * config.batch_size, count)

    def permutation(epoch):
        seed = np.random.SeedSequence([config.seed, epoch, 20261108])
        return np.random.default_rng(seed).permutation(count)

    order = permutation(epoch)
    while True:
        remaining = config.batch_size
        pieces = []
        while remaining:
            take = min(remaining, count - offset)
            pieces.append(order[offset : offset + take])
            remaining -= take
            offset += take
            if offset == count:
                epoch, offset = epoch + 1, 0
                order = permutation(epoch)
        yield np.concatenate(pieces)


def save(path, contents):
    temp = path.with_suffix(".tmp")
    temp.write_bytes(serialization.to_bytes(contents))
    temp.replace(path)


def train(root, run, config, *, resume=False, stop_after=None):
    if config.micro_batch <= 0 or config.batch_size % config.micro_batch:
        raise ValueError("Microbatch size must divide the batch size")
    target = config.updates if stop_after is None else stop_after
    if not 1 <= target <= config.updates:
        raise ValueError("Stop step outside training budget")
    dataset = Dataset(root, config.task)
    identity = dict(**asdict(config), dataset=dataset.fingerprint)
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = run / "resume.msgpack"
    if not resume and (checkpoint.exists() or (run / "best.msgpack").exists()):
        raise FileExistsError("Choose a fresh --run-dir or pass --resume")
    model = Classifier(config.task, config.width, config.layers)
    key = jax.random.PRNGKey(config.seed)
    arrays = dataset.open("train")
    sample = batch(arrays, np.arange(1))
    params = model.lazy_init(
        {"params": key, "dropout": key}, sample["inputs"], sample["lengths"]
    )["params"]
    tx = optimizer(params, config)
    state = tx.init(params)
    snapshot = {
        "config": identity,
        "params": params,
        "state": state,
        "step": 0,
        "selected": 0,
        "best_params": params,
        "accuracy": -1.0,
        "loss": float("inf"),
    }
    if resume:
        snapshot = serialization.from_bytes(snapshot, checkpoint.read_bytes())
        if snapshot["config"] != identity:
            raise ValueError("Checkpoint configuration or dataset has changed")
        params, state = snapshot["params"], snapshot["state"]
    start = snapshot["step"]
    if start > target:
        raise ValueError("Checkpoint exceeds requested stop step")
    indices = batches(len(arrays["labels"]), config, start)
    update = make_step(model, tx, config)
    validation = None
    for step in range(start + 1, target + 1):
        b = batch(arrays, next(indices))
        params, state, loss, norm = update(
            params, state, b, jax.random.fold_in(key, step)
        )
        if not np.isfinite(float(loss)) or not np.isfinite(float(norm)):
            raise FloatingPointError(f"Nonfinite loss or gradient at update {step}")
        if step == 1 or step % 100 == 0 or step == target:
            print(json.dumps({"step": step, "training_loss": float(loss)}), flush=True)
        if step % config.validation_interval == 0 or step == config.updates:
            if validation is None:
                validation = dataset.open("validation")
            score = metrics(model, params, validation, config.micro_batch)
            print(json.dumps({"step": step, "validation": score}), flush=True)
            if (score["accuracy"], -score["loss"]) > (
                snapshot["accuracy"],
                -snapshot["loss"],
            ):
                snapshot.update(
                    selected=step,
                    best_params=jax.device_get(params),
                    accuracy=score["accuracy"],
                    loss=score["loss"],
                )
        if step % 100 == 0 or step == target:
            snapshot.update(step=step, params=params, state=state)
            save(checkpoint, snapshot)
    if target == config.updates:
        save(
            run / "best.msgpack",
            {
                "config": identity,
                "params": snapshot["best_params"],
                "selected": snapshot["selected"],
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stop-after", type=int, help="Checkpoint and stop at this absolute step"
    )
    args = parser.parse_args()
    spec = TASKS[args.task]
    micro = spec.micro_batch if args.micro_batch_size is None else args.micro_batch_size
    config = Config(
        args.task, spec.updates, micro, spec.validation_interval, seed=args.seed
    )
    with jax.default_matmul_precision("highest"):
        train(
            args.data_dir,
            args.run_dir,
            config,
            resume=args.resume,
            stop_after=args.stop_after,
        )


if __name__ == "__main__":
    main()
