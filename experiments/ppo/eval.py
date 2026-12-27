"""Play fresh episodes with frozen parameters and normalization statistics."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import jax
import numpy as np
from flax import serialization

from .core import Config, act, initialize
from .rollout import Moments, environment_step


def evaluate(saved, env, episodes=64, seed=900042):
    if episodes < 1 or not 0 <= seed < 2**32:
        raise ValueError("Use a positive episode count and a 32-bit unsigned seed")
    config = Config(**saved["config"])
    state, zero, _ = initialize(config, env)
    state = serialization.from_state_dict(state, saved["runner"]["0"])
    inputs = Moments(**saved["stream"]["inputs"])
    key, _ = jax.random.split(jax.random.PRNGKey(seed))
    scores = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed if i == 0 else None)
        carry = zero
        total = 0.0
        reset = True
        while True:
            x = np.asarray(obs, np.float32)
            if config.normalize:
                x = inputs.scale(x - inputs.mean)
            carry, key, simulator, action, _, _ = act(
                state.apply_fn,
                state.params,
                carry,
                x,
                np.bool_(reset),
                key,
                evaluation=True,
            )
            obs, reward, terminated, truncated, _ = environment_step(
                env, np.asarray(action), simulator
            )
            total += float(reward)
            reset = False
            if terminated or truncated:
                scores.append(total)
                break
    return {
        "task": config.task,
        "training_seed": config.seed,
        "evaluation_seed": seed,
        "episodes": episodes,
        "mean_return": float(np.mean(scores)),
        "returns": scores,
    }


def main():
    from .envs import make_env

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--seed", type=int, default=900042)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    saved = serialization.msgpack_restore(args.checkpoint.read_bytes())
    with closing(make_env(saved["config"]["task"])) as env:
        result = evaluate(saved, env, args.episodes, args.seed)
    text = json.dumps(result, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
