"""RepeatFirstHard with one sampled guess and one reward after 831 observations."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from . import model

TASK = "RepeatFirstHard"
_, LENGTH, _, PREFIX = model.PLAN[TASK]
BOUNDARY = LENGTH - 16
BATCH = 4
UPDATES = 2048
GAMES = BATCH * UPDATES
ARMS = (*model.LAWS, "tbptt16", "readout")
TRUNCATE, READOUT = ARMS.index("tbptt16"), ARMS.index("readout")
OPTIMIZER = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.003, eps=1e-8))


def shared_games(seed, stream):
    """Use the same decks and final action uniforms as per-draw RepeatFirstHard."""
    count = {"train": PREFIX, "monitor": 128, "test": 256}[stream]
    cards, uniforms = model.sample_decks(TASK, stream, count, seeds=(seed,))
    return cards[:, 0].astype(np.uint8), uniforms[:, 0, LENGTH - 1]


def training_games(seed, count=GAMES):
    if not 1 <= count <= GAMES:
        raise ValueError("Invalid training game count")
    decks, uniforms = shared_games(seed, "train")
    extra = count - PREFIX
    if extra <= 0:
        return decks[:count], uniforms[:count]

    # Split into the complete reserved stream before slicing. Changing the number
    # of keys passed to split would otherwise change the trajectory on resume.
    keys = jax.random.split(jax.random.PRNGKey(41000 + seed), GAMES - PREFIX)
    suffix = np.empty((extra, LENGTH + 1), dtype=np.uint8)
    for start in range(0, extra, 512):
        end = min(start + 512, extra)
        suffix[start:end] = np.asarray(model.shuffle(keys[start:end]))
    noise = np.random.default_rng(46000 + seed).random(extra, dtype=np.float32)
    return np.concatenate((decks, suffix)), np.concatenate((uniforms, noise))


def tokens(deck):
    """Route the opening suit and subsequent suits to disjoint one-hot channels."""
    return deck[:LENGTH].astype(jnp.int32) + jnp.where(jnp.arange(LENGTH) == 0, 0, 4)


def terminal_state(a, b, indices, arm):
    def advance(h, index):
        return a[index] * h + b[index], None

    h, _ = jax.lax.scan(advance, jnp.zeros_like(a[0]), indices[:BOUNDARY])
    h = jnp.where(arm == TRUNCATE, jax.lax.stop_gradient(h), h)
    h, _ = jax.lax.scan(advance, h, indices[BOUNDARY:])
    return jnp.where(arm == READOUT, jax.lax.stop_gradient(h), h)


def loss(p, arm, decks, uniforms):
    # Weights are fixed during the game. Compute each possible transition once.
    law = jnp.where(arm < len(model.LAWS), arm, 0)

    def transition(x):
        return model.coefficients(p, law, x)[0][:2]

    a, b = jax.vmap(transition)(jnp.eye(model.D, dtype=p.dtype))

    def play(deck, uniform):
        h = terminal_state(a, b, tokens(deck), arm)
        pi = model.policy(p, h)[0]
        action = model.sample(pi, uniform)
        # The game deals independently of actions. Only the final guess is scored.
        reward = jnp.where(action == deck[0], 1.0, -1.0) / LENGTH
        return model.objective(p, h, action, reward), (action, reward, pi)

    losses, outputs = jax.vmap(play)(decks, uniforms)
    return jnp.mean(losses), outputs


@jax.jit
def train_chunk(pair, arm, decks, uniforms):
    positions = jnp.arange(model.NPARAM)
    frequencies = (positions < model.H * model.LOCAL) & (positions % model.LOCAL == 1)
    scale = jnp.where(frequencies, 0.1, 1.0)

    def update(pair, batch):
        p, state = pair
        (_, (_, rewards, _)), grad = jax.value_and_grad(loss, has_aux=True)(
            p, arm, *batch
        )
        changes, state = OPTIMIZER.update(grad, state, p)
        return (p + scale * changes, state), rewards

    return jax.lax.scan(update, pair, (decks, uniforms))


@jax.jit
def _play(p, arm, decks, uniforms):
    return jax.lax.map(lambda batch: loss(p, arm, *batch)[1], (decks, uniforms))


def batches(decks, uniforms):
    return decks.reshape(-1, BATCH, LENGTH + 1), uniforms.reshape(-1, BATCH)


def evaluate(p, arm, data):
    decks, uniforms = batches(*data)
    actions, rewards, probs = jax.device_get(_play(p, arm, decks, uniforms))
    if not np.isfinite(probs).all() or not np.allclose(probs.sum(-1), 1.0, atol=2e-6):
        raise FloatingPointError("Invalid policy probabilities")
    target = decks[..., 0]
    correct = actions == target
    expected = np.take_along_axis(probs, target[..., None], axis=-1)
    if not np.allclose(rewards, np.where(correct, 1, -1) / LENGTH):
        raise ValueError("Terminal scoring mismatch")
    return {
        "games": int(correct.size),
        "accuracy": float(correct.mean()),
        "expected_accuracy": float(expected.mean()),
        "signed_payoff": float(2 * correct.mean() - 1),
    }


def check_state(pair, step, index, initial):
    params, optimizer_state = jax.device_get(pair)
    if int(optimizer_state[1][0].count) != step:
        raise ValueError("Adam counter and checkpoint step differ")
    if not np.isfinite(params).all():
        raise FloatingPointError(f"Nonfinite parameters at update {step}")
    if index == READOUT and not np.array_equal(
        params[: model.CORE], initial[: model.CORE]
    ):
        raise ValueError("Readout training modified the frozen recurrence")
    if index == TRUNCATE:
        # Only the first draw can activate these eight projection coefficients.
        cols = [5, 6, 7, 8, 13, 14, 15, 16]
        before = model.unpack(np.asarray(initial))[0][:, cols]
        after = model.unpack(params)[0][:, cols]
        if not np.array_equal(before, after):
            raise ValueError("Opening-card content changed under TBPTT-16")


def run(directory, arm, seed, *, resume=False, stop_after=UPDATES, test=False):
    if not 1 <= stop_after <= UPDATES:
        raise ValueError(f"Stop step must be in 1..{UPDATES}")
    index = ARMS.index(arm)
    path = directory / "terminal.msgpack"
    initial = jnp.asarray(model.initialize(seed))
    snapshot = {
        "seed": seed,
        "arm": arm,
        "step": 0,
        "pair": (initial, OPTIMIZER.init(initial)),
    }
    if resume or test:
        snapshot = serialization.from_bytes(snapshot, path.read_bytes())
        if snapshot["seed"] != seed or snapshot["arm"] != arm:
            raise ValueError("Checkpoint seed or training condition differs")
    elif path.exists():
        raise FileExistsError("Choose a new --run-dir or use --resume")
    pair, step = snapshot["pair"], snapshot["step"]
    check_state(pair, step, index, initial)
    if test:
        if step != UPDATES:
            raise ValueError("Test evaluation requires the final checkpoint")
        result = evaluate(pair[0], index, shared_games(seed, "test"))
        print(json.dumps({"arm": arm, "seed": seed, "step": step, "test": result}))
        return result
    if step > stop_after:
        raise ValueError("Checkpoint is past the requested stop step")
    directory.mkdir(parents=True, exist_ok=True)
    decks, uniforms = batches(*training_games(seed, stop_after * BATCH))
    monitor = shared_games(seed, "monitor")
    if not step:
        print(
            json.dumps({"step": 0, "monitor": evaluate(initial, index, monitor)}),
            flush=True,
        )

    while step < stop_after:
        end = min(stop_after, (step // 64 + 1) * 64)
        pair, rewards = train_chunk(pair, index, decks[step:end], uniforms[step:end])
        check_state(pair, end, index, initial)
        step = end
        info = {
            "step": step,
            "training_accuracy": float(np.mean(np.asarray(rewards) > 0)),
        }
        if step % 256 == 0:
            info["monitor"] = evaluate(pair[0], index, monitor)
        snapshot.update(step=step, pair=pair)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(serialization.to_bytes(snapshot))
        temp.replace(path)
        print(json.dumps(info), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="current")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--stop-after", type=int, default=UPDATES, help="Absolute update number"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--resume", action="store_true")
    action.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate last weights on held-out games",
    )
    args = parser.parse_args()
    if args.evaluate and args.stop_after != UPDATES:
        parser.error("--evaluate only uses the final checkpoint")
    run(
        args.run_dir,
        args.arm,
        args.seed,
        resume=args.resume,
        stop_after=args.stop_after,
        test=args.evaluate,
    )


if __name__ == "__main__":
    main()
