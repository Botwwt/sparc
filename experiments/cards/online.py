"""Train and evaluate SPARC with a reward after each scored draw."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from . import model as m


def play(task, params, law, deck, uniforms, learn):
    """Advance one policy through one game, preserving Adam across games."""
    _, length, lag, _ = m.PLAN[task]

    def draw(carry, t):
        weights, memory = carry
        p = weights[0] if learn else weights
        x = m.features(jax.nn.one_hot(deck[t], 4), t == 0)
        if learn:
            memory, _ = m.trace(p, law, memory, x)
            h = memory[0]
        else:
            (a, b, _, _), _ = m.coefficients(p, law, x)
            h = memory = a * memory + b
        action = m.sample(m.policy(p, h)[0], uniforms[t])
        target = deck[t - lag] if lag else deck[0]
        reward = jnp.where(
            t < lag, 0.0, jnp.where(action == target, 1.0, -1.0) / (length - lag)
        )
        if learn:

            def adjust(pair):
                return m.update(pair, m.gradient(p, memory, action, reward))

            weights = (
                jax.lax.cond(t >= lag, adjust, lambda pair: pair, weights)
                if lag
                else adjust(weights)
            )
        return (weights, memory), (action.astype(jnp.uint8), reward)

    memory = m.zero() if learn else m.zero()[0]
    (params, _), (actions, rewards) = jax.lax.scan(
        draw, (params, memory), jnp.arange(length)
    )
    return params, (actions, rewards.sum())


def paired(task, params, laws, cards, uniforms, learn):
    # Batch over laws and then seeds. Each seed supplies the same draws to
    # every law, even once the policies start choosing different actions.
    def group(weights, law):
        return jax.vmap(lambda p, c, u: play(task, p, law, c, u, learn))(
            weights, cards, uniforms
        )

    return jax.vmap(group)(params, laws)


@partial(jax.jit, static_argnums=0)
def train_block(task, pairs, laws, dataset):
    return jax.lax.scan(
        lambda ps, data: paired(task, ps, laws, *data, True), pairs, dataset
    )


@partial(jax.jit, static_argnums=0)
def frozen_block(task, weights, laws, dataset):
    return jax.vmap(lambda c, u: paired(task, weights, laws, c, u, False)[1])(*dataset)


def validate(task, cards, records):
    """Recover raw returns independently from the sampled actions."""
    actions, rewards = jax.device_get(records)
    _, length, lag, _ = m.PLAN[task]
    targets = cards[:, None, :, : length - lag] if lag else cards[:, None, :, :1]
    scores = 2 * (actions[..., lag:] == targets).mean(axis=-1) - 1
    np.testing.assert_allclose(scores, rewards, atol=5e-6)
    return scores


def evaluate(task, weights, laws, dataset):
    scores = []
    for i in range(0, len(dataset[0]), 32):
        batch = tuple(x[i : i + 32] for x in dataset)
        scores.append(
            validate(task, batch[0], frozen_block(task, weights, laws, batch))
        )
    return np.concatenate(scores)


def summarize(scores, names):
    """Reduce game returns first, preserving the pairing across training seeds."""
    means = scores.mean(axis=0)
    rows = {}
    for name, values in zip(names, means, strict=True):
        row = {
            "per_seed": values.tolist(),
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
        }
        if "current" in names and name != "current":
            diff = means[names.index("current")] - values
            row["current_minus_condition"] = float(diff.mean())
            if len(values) == 10:
                # Two-sided Student t critical value for the ten-seed study.
                margin = 2.2621571628540993 * diff.std(ddof=1) / np.sqrt(10)
                row["paired_95_interval"] = [
                    float(diff.mean() - margin),
                    float(diff.mean() + margin),
                ]
        rows[name] = row
    return rows


def commit(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def run(
    task,
    output,
    seeds=m.SEEDS,
    laws=m.LAWS,
    episodes=None,
    eval_episodes=None,
    monitor_episodes=128,
    resume=False,
    eval_only=False,
    stop_after=None,
):
    """Run a matched set of trials. Checkpoints are at game boundaries."""
    _, length, lag, budget = m.PLAN[task]
    episodes = budget if episodes is None else episodes
    if eval_episodes is None:
        eval_episodes = 1024 if task.endswith("Easy") else 256
    if min(episodes, eval_episodes, monitor_episodes) < 1:
        raise ValueError("All game counts must be positive")
    if (
        not seeds
        or not laws
        or len(set(seeds)) != len(seeds)
        or len(set(laws)) != len(laws)
    ):
        raise ValueError("Supply distinct seeds and distinct laws")
    if stop_after is not None and not 1 <= stop_after <= episodes:
        raise ValueError("Stop after a positive number of games within the budget")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.msgpack"
    config = {
        "task": task,
        "seeds": list(seeds),
        "laws": list(laws),
        "episodes": episodes,
        "monitor_episodes": monitor_episodes,
    }
    law_ids = jnp.array([m.LAWS.index(name) for name in laws])
    weights = jnp.tile(
        jnp.stack([m.initialize(s) for s in seeds])[None], (len(laws), 1, 1)
    )
    pairs = (weights, jax.vmap(jax.vmap(m.TX.init))(weights))
    done = 0
    history, monitor = [], []
    if resume or eval_only:
        saved = serialization.msgpack_restore(checkpoint.read_bytes())
        if config != saved["config"]:
            raise ValueError("Run settings differ from saved training settings")
        pairs = jax.device_put(serialization.from_state_dict(pairs, saved["pairs"]))
        history, monitor = saved["history"], saved["monitor"]
        done = len(history)
        if eval_only and done != episodes:
            raise ValueError(
                "Resume the unfinished training run before final evaluation"
            )
    elif checkpoint.exists():
        raise FileExistsError("Use --resume, --eval-only or a fresh output path")

    if done < episodes:
        # The requested number of games affects jax.random.split. Rebuild
        # the full stream even if a checkpoint falls partway through it.
        games = m.sample_decks(task, "train", episodes, seeds)
        monitoring = m.sample_decks(task, "monitor", monitor_episodes, seeds)
        boundaries = np.unique(np.rint(np.linspace(0, episodes, 9)).astype(int))

        def observe():
            values = evaluate(task, pairs[0], law_ids, monitoring).mean(axis=0)
            monitor.append({"games": done, "returns": values.tolist()})

        if not done:
            observe()
        for boundary in boundaries[boundaries > done]:
            end = min(int(boundary), stop_after or episodes)
            if end <= done:
                break
            data = tuple(x[done:end] for x in games)
            pairs, records = train_block(task, pairs, law_ids, data)
            if not np.isfinite(np.asarray(pairs[0])).all():
                raise FloatingPointError(f"Nonfinite parameters by game {end}")
            history.extend(validate(task, data[0], records).tolist())
            done = end
            if not np.all(np.asarray(pairs[1][1][0].count) == done * (length - lag)):
                raise RuntimeError("Unexpected number of Adam updates")
            if done == boundary:
                observe()
            payload = {
                "config": config,
                "history": history,
                "monitor": monitor,
                "pairs": serialization.to_state_dict(jax.device_get(pairs)),
            }
            commit(checkpoint, serialization.msgpack_serialize(payload))
            print(f"{task} {done}/{episodes} games per policy", flush=True)
            if done == stop_after:
                break
    if done < episodes:
        return {"games": done, "status": "checkpointed"}

    test = m.sample_decks(task, "test", eval_episodes, seeds)
    scores = evaluate(task, pairs[0], law_ids, test)
    conditions = list(laws)
    if "current" in laws:
        # Switch off reuses the same fitted policy and the same uniforms.
        idx = laws.index("current")
        off = evaluate(
            task, pairs[0][idx : idx + 1], jnp.array([m.LAWS.index("train_off")]), test
        )
        scores = np.concatenate((scores, off), axis=1)
        conditions.append("switch_off")
    result = {
        **config,
        "updates_per_policy": done * (length - lag),
        "eval_episodes": eval_episodes,
        "conditions": conditions,
        "test": summarize(scores, conditions),
    }
    if eval_episodes > 256:
        result["first_256"] = summarize(scores[:256], conditions)
    np.savez_compressed(
        output / "returns.npz",
        train=np.asarray(history),
        test=scores,
        monitor_games=np.array([r["games"] for r in monitor]),
        monitor=np.array([r["returns"] for r in monitor]),
    )
    commit(
        output / "result.json",
        (json.dumps(result, indent=2, allow_nan=False) + "\n").encode(),
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=m.PLAN, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=m.SEEDS)
    p.add_argument("--laws", choices=m.LAWS, nargs="+", default=m.LAWS)
    p.add_argument("--episodes", type=int)
    p.add_argument("--monitor-episodes", type=int, default=128)
    p.add_argument("--eval-episodes", type=int)
    p.add_argument("--stop-after", type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--eval-only", action="store_true")
    args = p.parse_args()
    with jax.default_device(jax.devices("cpu")[0]):
        result = run(**vars(args))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
