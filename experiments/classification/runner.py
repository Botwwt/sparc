"""Full BPTT over complete sequences with a fixed final checkpoint."""

import hashlib
import json
import math
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax import serialization, traverse_util
from flax.core import bind
from flax.linen import initializers
from flax.training.train_state import TrainState

from sparc import SPARCSequenceClassifier
from sparc.initialization import (
    content_initializer,
    decay_log_initializer,
    frequency_log_initializer,
    matrix_initializer,
    readout_initializer,
    write_log_gain_initializer,
)
from sparc.training.bptt import classification_update, parameter_labels

from .data import TASKS, load_split


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    if isinstance(payload, dict):
        payload = (json.dumps(payload, allow_nan=False, indent=2) + "\n").encode()
    tmp.write_bytes(payload)
    tmp.replace(path)


def learning_rate(step, steps):
    warmup = steps // 10
    peak, floor = 0.001953125, 1e-6
    phase = jnp.pi * (step + 1 - warmup) / (steps - warmup)
    return jnp.where(
        step < warmup,
        floor + (peak - floor) * step / max(warmup - 1, 1),
        floor + (peak - floor) * 0.5 * (1 + jnp.cos(phase)),
    )


def model_for(config, training):
    return SPARCSequenceClassifier(
        class_count=TASKS[config["task"]][-1],
        model_width=config["width"],
        modes=config["width"],
        layer_count=config["layers"],
        max_phase=2 * math.pi,
        dropout_rate=0.1,
        training=training,
    )


def generate_parameters(key, model):
    """Draw the shared initial values in the paired experiment's Flax RNG scopes."""
    root = bind({}, rngs={"params": key}, mutable=True)
    encoder = root.push("encoder")
    width, modes = model.model_width, model.modes

    def dense(scope, inputs, outputs):
        kernel = initializers.lecun_normal()(
            scope.make_rng("params"), (inputs, outputs)
        )
        return {"kernel": kernel, "bias": jnp.zeros(outputs, dtype=jnp.float32)}

    params = {
        "embedding": dense(encoder.push("encoder"), 1, width),
        "classifier": dense(root.push("decoder"), width, model.class_count),
    }
    for index in range(model.layer_count):
        block = encoder.push(f"layers_{index}")
        seq = block.push("seq")

        def draw(initializer, *args, scope=seq):
            return initializer(scope.make_rng("params"), *args)

        # The gain consumes a key even though its value is determined by the poles.
        # Subsequent random draws depend on this ordering.
        frequency = draw(frequency_log_initializer(model.max_phase), (modes,))
        decay = draw(decay_log_initializer(model.r_min, model.r_max), (modes,))
        content = content_initializer(width)
        readout = readout_initializer(modes)
        recurrent = {
            "frequency_log": frequency,
            "decay_log": decay,
            "write_log_gain": draw(write_log_gain_initializer, decay, frequency),
            "content_real": draw(content, (modes, width)).T,
            "content_imag": draw(content, (modes, width)).T,
            "readout_real": draw(readout, (width, modes)),
            "readout_imag": draw(readout, (width, modes)),
            "skip": draw(matrix_initializer(1.0), (width,)),
            "phase_controller": jnp.zeros(width + 1, dtype=jnp.float32),
            "retention_controller": jnp.zeros(width + 1, dtype=jnp.float32),
            "write_phase_response": jnp.zeros(modes, dtype=jnp.float32),
            "write_retention_response": jnp.zeros(modes, dtype=jnp.float32),
        }
        params[f"layer_{index}"] = {
            "sparc": recurrent,
            "normalization": {
                "bias": jnp.zeros(width, dtype=jnp.float32),
                "scale": jnp.ones(width, dtype=jnp.float32),
            },
            "glu_value": dense(block.push("out1"), width, width),
            "glu_gate": dense(block.push("out2"), width, width),
        }
    return params


def paired_parameters(params, source):
    """Import a seed-matched reference initializer into the public model layout."""
    recurrent = {
        "content_real": "B_re",
        "content_imag": "B_im",
        "frequency_log": "theta_log",
        "decay_log": "nu_log",
        "write_log_gain": "gamma_log",
        "readout_real": "C_re",
        "readout_imag": "C_im",
        "skip": "D",
    }
    modules = {
        "normalization": "normalization",
        "glu_value": "out1",
        "glu_gate": "out2",
    }
    flat = traverse_util.flatten_dict(params)
    with np.load(source, allow_pickle=False) as archive:
        for path, target in flat.items():
            layer, name = path[0], path[-1]
            if layer == "embedding":
                key = f"encoder/encoder/{name}"
            elif layer == "classifier":
                key = f"decoder/{name}"
            else:
                prefix = f"encoder/layers_{layer.removeprefix('layer_')}"
                if path[1] == "sparc":
                    if name not in recurrent:
                        # Shared controls and write responses start at zero.
                        continue
                    key = f"{prefix}/seq/{recurrent[name]}"
                else:
                    key = f"{prefix}/{modules[path[1]]}/{name}"
            value = archive[key]
            if name in ("content_real", "content_imag"):
                value = value.T
            if value.shape != target.shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid initializer for {key}")
            flat[path] = jnp.asarray(value, dtype=target.dtype)
    return traverse_util.unflatten_dict(flat)


def apply_training(model, variables, inputs, *, rngs):
    """Use the paired classifier's per-example keys with the public batched model."""

    def example_keys(key):
        encoder = bind({}, rngs={"dropout": key}).push("encoder")
        keys = {}
        for i in range(model.layer_count):
            # The original block called one named Dropout twice. The public
            # block calls two modules, so map both paths to the same RNG stream.
            scope = encoder.push(f"layers_{i}").push("drop")
            for j in range(2):
                keys[(f"layer_{i}", f"Dropout_{j}")] = scope.make_rng("dropout")
        return keys

    keys = jax.vmap(example_keys)(jax.random.split(rngs["dropout"], inputs.shape[0]))

    def intercept(next_fn, args, kwargs, context):
        if isinstance(context.module, nn.Dropout) and context.method_name == "__call__":
            per_example = keys[context.module.scope.path]
            # Preserve the singleton batch axis for time-broadcast dropout.
            return jax.vmap(lambda x, key: next_fn(x[None], rng=key)[0])(
                args[0], per_example
            )
        return next_fn(*args, **kwargs)

    with nn.intercept_methods(intercept):
        return model.apply(variables, inputs)


def initialize(config, initial_weights=None):
    model = model_for(config, training=True)
    # The paired initializers were generated on CPU, even for accelerator runs.
    device = jax.local_devices()[0]
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        key, dropout = jax.random.split(jax.random.PRNGKey(config["seed"]))
        params_key, _ = jax.random.split(key)
        params = generate_parameters(params_key, model)
        if initial_weights is not None:
            params = paired_parameters(params, initial_weights)
    params, dropout = jax.device_put((params, dropout), device)

    def rate(t):
        return learning_rate(t, config["steps"])

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(
            {
                "regular": optax.adamw(rate, weight_decay=0.05),
                "recurrent": optax.adam(lambda t: rate(t) * 0.25),
            },
            parameter_labels(params),
        ),
    )
    state = TrainState.create(
        apply_fn=partial(apply_training, model), params=params, tx=tx
    )
    return state, dropout


def batches(seed, count, batch_size, start, stop):
    per_epoch = count // batch_size
    if not per_epoch:
        raise ValueError("Batch size exceeds training split")
    for step in range(start, stop):
        epoch, index = divmod(step, per_epoch)
        if index == 0 or step == start:
            order = np.random.default_rng(seed + 1_000_003 * epoch).permutation(count)
        yield step, order[index * batch_size : (index + 1) * batch_size]


@jax.default_matmul_precision("highest")
def train(
    data: Path,
    output: Path,
    *,
    seed=42,
    width=64,
    layers=4,
    steps=20000,
    batch_size=32,
    checkpoint_every=250,
    resume=False,
    stop_after=None,
    initial_weights=None,
):
    if (
        min(steps, width, layers, batch_size, checkpoint_every) < 1
        or not 0 <= seed < 2**32
    ):
        raise ValueError(
            "Expected positive sizes, intervals and steps, and a uint32 seed"
        )
    stop = steps if stop_after is None else stop_after
    if not 1 <= stop <= steps:
        raise ValueError("--stop-after must be between 1 and --steps")
    task, x, y, stats = load_split(data, training=True)
    if batch_size > len(y):
        raise ValueError("Batch size exceeds training split")
    digest = hashlib.sha256(np.ascontiguousarray(x))
    digest.update(y)
    config = {
        "task": task,
        "seed": seed,
        "width": width,
        "layers": layers,
        "steps": steps,
        "batch_size": batch_size,
        "stats": stats,
        "train_sha256": digest.hexdigest(),
        "initializer_sha256": hashlib.sha256(initial_weights.read_bytes()).hexdigest()
        if initial_weights is not None
        else None,
    }
    output.mkdir(exist_ok=True, parents=True)
    manifest, checkpoint = output / "config.json", output / "resume.msgpack"
    if resume:
        if json.loads(manifest.read_text()) != config:
            raise ValueError(
                "Resume requires identical training data and configuration"
            )
    elif (
        manifest.exists() or checkpoint.exists() or (output / "final.msgpack").exists()
    ):
        raise ValueError("Run exists. Choose a new output directory or use --resume")
    else:
        save(manifest, config)

    state, dropout = initialize(config, initial_weights)
    if resume and checkpoint.exists():
        state = serialization.from_bytes(state, checkpoint.read_bytes())
    start = int(state.step)
    if not 0 <= start <= stop:
        raise ValueError("Incompatible resume step")
    update = jax.jit(classification_update)
    for step, indices in batches(seed, len(y), batch_size, start, stop):
        key = jax.random.fold_in(dropout, step)
        state, loss, _ = update(state, x[indices], y[indices], key)
        completed = step + 1
        commit = completed % checkpoint_every == 0 or completed == stop
        if commit or completed == 1 or completed % 50 == 0:
            if not math.isfinite(float(loss)):
                raise FloatingPointError(f"Nonfinite training loss at step {completed}")
            print(
                json.dumps({"step": completed, "train_loss": float(loss)}), flush=True
            )
        if commit:
            save(checkpoint, serialization.to_bytes(state))
    if stop == steps:
        save(output / "final.msgpack", serialization.to_bytes(state.params))
    return {"task": task, "seed": seed, "step": stop, "finished": stop == steps}


@jax.default_matmul_precision("highest")
def evaluate(data: Path, output: Path):
    config = json.loads((output / "config.json").read_text())
    final = (output / "final.msgpack").read_bytes()
    params = serialization.msgpack_restore(final)
    task, x, y, _ = load_split(data, training=False, stats=config["stats"])
    if task != config["task"]:
        raise ValueError("Test dataset does not match the training task")
    batch = config["batch_size"]
    predict = jax.jit(model_for(config, training=False).apply)
    hits = 0
    loss = 0.0
    for start in range(0, len(y), batch):
        chunk = x[start : start + batch]
        padded = np.pad(chunk, ((0, batch - len(chunk)), (0, 0), (0, 0)))
        log_probs = np.asarray(predict({"params": params}, padded))[: len(chunk)]
        if not np.isfinite(log_probs).all():
            raise FloatingPointError("Nonfinite test predictions")
        labels = y[start : start + batch]
        hits += int(np.count_nonzero(log_probs.argmax(-1) == labels))
        loss -= float(log_probs[np.arange(len(labels)), labels].sum(dtype=np.float64))
    result = {
        "task": task,
        "seed": config["seed"],
        "steps": config["steps"],
        "selection": "final",
        "checkpoint_sha256": hashlib.sha256(final).hexdigest(),
        "hits": hits,
        "test_count": len(y),
        "test_accuracy": hits / len(y),
        "test_loss": loss / len(y),
    }
    save(output / "result.json", result)
    return result
