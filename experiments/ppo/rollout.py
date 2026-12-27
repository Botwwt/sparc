"""One environment, one persistent recurrent carry and one cache per rollout."""

from dataclasses import asdict, dataclass

import jax
import numpy as np

from .core import Transition, act


@dataclass
class Moments:
    mean: float = 0.0
    variance: float = 1.0
    count: float = 1e-4

    def add(self, values):
        values = np.asarray(values, np.float64)
        n = values.size
        delta = float(values.mean()) - self.mean
        total = self.count + n
        correction = delta**2 * self.count * n / total
        self.variance = (
            self.variance * self.count + float(values.var()) * n + correction
        ) / total
        self.mean += delta * n / total
        self.count = total

    def scale(self, x):
        return np.asarray(x / np.sqrt(self.variance + 1e-8), dtype=np.float32)


def environment_step(env, sample, key):
    space = env.action_space
    if hasattr(env, "set_step_key"):
        env.set_step_key(key)
    if hasattr(space, "n"):
        return env.step(int(sample))
    action = sample.reshape(space.shape)
    # Pendulum exposes the original draw as a previous-action feature and
    # applies the clip inside its dynamics.
    if getattr(env, "task", None) != "pendulum":
        action = np.clip(action, space.low, space.high)
    return env.step(action)


class Stream:
    """Preserve partial episodes and running statistics across PPO updates."""

    def __init__(self, env, config, saved=None):
        self.env = env
        self.config = config
        self.inputs = Moments()
        self.returns = Moments()
        self.discounted = 0.0
        if saved is None:
            self.reset(config.seed)
        else:
            env.set_state(saved["environment"])
            self.start = saved["start"]
            self.raw = saved["raw"]
            self.total = saved["total"]
            self.inputs = Moments(**saved["inputs"])
            self.returns = Moments(**saved["returns"])
            self.discounted = saved["discounted"]

    def reset(self, seed=None):
        self.raw = np.asarray(self.env.reset(seed=seed)[0], np.float32)
        self.start = True
        self.total = 0.0
        if self.config.normalize:
            self.inputs.add(self.raw)

    def snapshot(self):
        return {
            "environment": self.env.get_state(),
            "start": self.start,
            "raw": self.raw,
            "total": self.total,
            "inputs": asdict(self.inputs),
            "returns": asdict(self.returns),
            "discounted": self.discounted,
        }

    @property
    def observation(self):
        if self.config.normalize:
            return self.inputs.scale(self.raw - self.inputs.mean)
        return self.raw

    def step(self, sample, key):
        obs, reward, terminated, truncated, _ = environment_step(self.env, sample, key)
        done = bool(terminated or truncated)
        self.total += float(reward)
        completed = self.total if done else None
        if done:
            self.reset()
        else:
            self.start = False
            self.raw = np.asarray(obs, np.float32)
            if self.config.normalize:
                self.inputs.add(self.raw)
        if self.config.normalize:
            # The original single-environment wrapper pools observation
            # coordinates and uses the current transition's terminal mask.
            self.discounted = float(reward) + self.config.gamma * self.discounted * (
                1 - done
            )
            self.returns.add(self.discounted)
            reward = self.returns.scale(reward)
        return np.float32(reward), done, completed


def collect(stream, state, carry, key):
    n = stream.config.rollout_steps
    cache = jax.tree.map(lambda x: np.empty((n, *x.shape[1:]), x.dtype), carry)
    rows, completed = [], []
    for t in range(n):
        observation = stream.observation.copy()
        reset = np.bool_(stream.start)
        previous = carry
        carry, key, simulator, action, value, prob = act(
            state.apply_fn, state.params, carry, observation, reset, key
        )
        previous, action, value, prob = jax.device_get((previous, action, value, prob))
        jax.tree.map(lambda buf, x, i=t: np.copyto(buf[i : i + 1], x), cache, previous)
        reward, done, total = stream.step(action, simulator)
        if done:
            completed.append(total)
        rows.append((observation, reset, action, value, prob, reward, done))
    batch = Transition(cache, *(np.stack(x) for x in zip(*rows)))
    # Bootstrap without consuming the next input or advancing the sampler.
    _, _, _, _, bootstrap, _ = act(
        state.apply_fn,
        state.params,
        carry,
        stream.observation,
        np.bool_(stream.start),
        key,
    )
    return batch, bootstrap, carry, key, completed
