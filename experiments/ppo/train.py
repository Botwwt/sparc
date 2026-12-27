"""Train a single SPARC PPO seed and record raw episode returns."""

import argparse
import json
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from .core import initialize, protocol, update
from .rollout import Stream, collect


def commit(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def final_score(rows):
    window = rows[-100:]
    if len(window) < 100 or any(not r["completed_episode_count"] for r in window):
        return None
    return float(
        np.mean(
            [
                r["completed_episode_return_sum"] / r["completed_episode_count"]
                for r in window
            ]
        )
    )


def train(config, env, output, updates, resume=False, save_every=8):
    if updates < 1 or save_every < 1:
        raise ValueError("Use positive update and checkpoint intervals")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint.msgpack"
    log = output / "rollouts.jsonl"
    state, carry, key = initialize(config, env)
    rows = []
    if resume:
        saved = serialization.msgpack_restore(checkpoint.read_bytes())
        if saved["config"] != asdict(config):
            raise ValueError("Resume configuration does not match the checkpoint")
        state, carry, key = jax.device_put(
            serialization.from_state_dict((state, carry, key), saved["runner"])
        )
        stream = Stream(env, config, saved["stream"])
        rows = json.loads(saved["history"])
        if (
            len(rows) > updates
            or int(state.step) != len(rows) * config.epochs * config.minibatches
        ):
            raise ValueError("Inconsistent update count")
        commit(log, "".join(json.dumps(r) + "\n" for r in rows).encode())
    else:
        if checkpoint.exists() or log.exists():
            raise FileExistsError("Use --resume or specify a fresh output directory")
        stream = Stream(env, config)

    def save():
        payload = {
            "config": asdict(config),
            "runner": serialization.to_state_dict((state, carry, key)),
            "stream": stream.snapshot(),
            "history": json.dumps(rows, allow_nan=False),
        }
        commit(checkpoint, serialization.msgpack_serialize(jax.device_get(payload)))

    if not resume:
        save()
    for i in range(len(rows) + 1, updates + 1):
        batch, last, carry, key, returns = collect(stream, state, carry, key)
        state, key, metrics = update(config, state, batch, last, key)
        del batch
        row = dict(
            update=i,
            env_steps=i * config.rollout_steps,
            completed_episode_count=len(returns),
            completed_episode_return_sum=sum(returns),
            completed_episode_return=sum(returns) / max(1, len(returns)),
            **{k: float(v) for k, v in metrics.items()},
        )
        if not all(np.isfinite(x) for x in row.values()):
            raise FloatingPointError(f"Nonfinite diagnostics at update {i}")
        rows.append(row)
        line = json.dumps(row)
        with log.open("a", encoding="utf-8", newline="\n") as fp:
            fp.write(line + "\n")
        if i % save_every == 0 or i == updates:
            save()
            print(line, flush=True)
    result = {
        "config": asdict(config),
        "updates": updates,
        "env_steps": updates * config.rollout_steps,
        "optimizer_steps": int(state.step),
        "final_100_rollout_mean_return": final_score(rows),
    }
    commit(output / "result.json", (json.dumps(result, indent=2) + "\n").encode())
    return result


def main():
    from .envs import TASKS, make_env

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--updates", type=int, help="Total updates including restored updates"
    )
    p.add_argument("--save-every", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    for name in ("rollout-steps", "minibatches", "epochs", "modes", "learning-rate"):
        p.add_argument("--" + name, type=float if name == "learning-rate" else int)
    args = p.parse_args()
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k in ("rollout_steps", "minibatches", "epochs", "modes", "learning_rate")
        and v is not None
    }
    config = protocol(args.task, args.seed, **overrides)
    updates = config.budget if args.updates is None else args.updates
    with closing(make_env(config.task)) as env:
        result = train(config, env, args.output, updates, args.resume, args.save_every)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
