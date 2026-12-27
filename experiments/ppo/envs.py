"""Single-environment adapters for the POPGym Easy and Brax-P protocols."""

from functools import lru_cache

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces

# The archived position masks are prefixes of the positional Brax observations.
_CONTROL = {
    "ant": ("ant", 13),
    "walker": ("walker2d", 8),
    "hopper": ("hopper", 5),
    "cheetah": ("halfcheetah", 9),
}
CONTROL_TASKS = tuple(_CONTROL)
# (raw observation size, number of actions, episode length)
_CARDS = {
    "autoencode": (6, 4, 103),
    "countrecall": (4, 27, 51),
    "repeatfirst": (4, 4, 51),
    "repeatprevious": (4, 4, 52),
    "higherlower": (13, 2, 51),
}
TASKS = (*_CARDS, "pendulum", *CONTROL_TASKS)


@jax.jit
def _reset_pendulum(key):
    high = jnp.array([jnp.pi, 1.0])
    state = jax.random.uniform(key, (2,), minval=-high, maxval=high)
    return state, _sensor(state[0], jax.random.split(key)[0])


def _sensor(angle, key):
    position = jnp.array([jnp.cos(angle), jnp.sin(angle)])
    return position + 0.1 * jax.random.normal(key, (2,))


@jax.jit
def _step_pendulum(state, torque, key):
    angle, speed = state
    angle_error = (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi
    cost = angle_error**2 + 0.1 * speed**2 + 0.001 * torque**2
    # POPGym's reward transform centers the per-step cost at half its range.
    reward = (1 - 2 * cost / 16.2736044) / 200
    speed = jnp.clip(speed + 0.05 * (15 * jnp.sin(angle) + 3 * torque), -8, 8)
    angle = angle + 0.05 * speed
    return jnp.array([angle, speed]), _sensor(angle, key), reward


class MemoryEnv(gym.Env):
    """Easy tasks with a previous-action vector and episode-start bit."""

    def __init__(self, task):
        self.task = task
        if task == "pendulum":
            raw_size, actions, self.length = 2, 1, 200
            self.action_space = spaces.Box(-2.0, 2.0, shape=(1,))
        else:
            raw_size, actions, self.length = _CARDS[task]
            self.action_space = spaces.Discrete(actions)
        self.raw_size = raw_size
        self.observation_space = spaces.Box(-np.inf, np.inf, (raw_size + actions + 1,))
        self.key = jax.random.PRNGKey(0)
        self._step_key = None
        self._reset_key = None

    def set_step_key(self, key):
        # Gymnax splits the caller's key into a transition and a potential reset.
        self._step_key, self._reset_key = jax.random.split(key)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.key = jax.random.PRNGKey(seed)
        if seed is not None or self._reset_key is None:
            self.key, key = jax.random.split(self.key)
        else:
            key = self._reset_key
        self._step_key = self._reset_key = None
        self.t = 0
        if self.task == "pendulum":
            self.state, raw = _reset_pendulum(key)
        elif self.task == "countrecall":
            # The visible value counts toward the answer to the current query.
            _, value_key, query_key = jax.random.split(key, 3)
            values = jnp.arange(52) % 2
            self.values = np.asarray(jax.random.permutation(value_key, values))
            self.queries = np.asarray(jax.random.permutation(query_key, values))
            self.counts = np.stack([np.cumsum(self.values == i) for i in range(2)])
        else:
            kinds = 13 if self.task == "higherlower" else 4
            self.cards = np.asarray(jax.random.permutation(key, jnp.arange(52) % kinds))
        return self._obs(raw if self.task == "pendulum" else None), {}

    def _obs(self, raw=None, previous=None):
        obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        if raw is not None:
            obs[:2] = raw
        elif self.task == "autoencode":
            obs[int(self.t < 51)] = 1
            obs[2 + (self.cards[self.t] if self.t < 52 else 0)] = 1
        elif self.task == "countrecall":
            obs[self.values[self.t]] = 1
            obs[2 + self.queries[self.t]] = 1
        else:
            obs[self.cards[min(self.t, 51)]] = 1
        if previous is None:
            obs[-1] = 1
        elif self.task == "pendulum":
            obs[-2] = previous
        else:
            obs[self.raw_size + previous] = 1
        return obs

    def _score(self, action):
        t = self.t
        if self.task == "repeatfirst":
            target, scale = self.cards[0], 51
        elif self.task == "repeatprevious":
            if t < 4:
                return 0.0
            target, scale = self.cards[t - 4], 48
        elif self.task == "countrecall":
            target, scale = self.counts[self.queries[t], t], 51
        elif self.task == "autoencode":
            if t < 51:
                return 0.0
            target, scale = self.cards[102 - t], 52
        else:
            difference = self.cards[t + 1] - self.cards[t]
            if difference == 0:
                return 0.0
            target, scale = int(difference < 0), 52
        return (1.0 if action == target else -1.0) / scale

    def step(self, action):
        if self.t >= self.length:
            raise RuntimeError("reset the environment before starting another episode")
        raw = None
        if self.task == "pendulum":
            action = np.float32(np.asarray(action).item())
            torque = np.clip(action, -2, 2).astype(np.float32)
            if self._step_key is not None:
                noise = self._step_key
            else:
                self.key, noise = jax.random.split(self.key)
            self.state, raw, reward = _step_pendulum(self.state, torque, noise)
        else:
            action = int(action)
            if not self.action_space.contains(action):
                raise ValueError("invalid discrete action")
            reward = self._score(action)
        self._step_key = None
        self.t += 1
        if self.t < self.length:
            self._reset_key = None
        return self._obs(raw, action), float(reward), self.t == self.length, False, {}

    def get_state(self):
        return {
            k: np.asarray(getattr(self, k))
            for k in ("t", "key", "state", "values", "queries", "counts", "cards")
            if hasattr(self, k)
        }

    def set_state(self, saved):
        self.key = jnp.asarray(saved["key"])
        self.t = int(saved["t"])
        for name in ("values", "queries", "counts", "cards"):
            if name in saved:
                setattr(self, name, np.asarray(saved[name]))
        if self.task == "pendulum":
            self.state = jnp.asarray(saved["state"])


@lru_cache(maxsize=4)
def _simulator(name):
    from brax import envs
    from brax.envs.wrappers.training import AutoResetWrapper, EpisodeWrapper

    task = envs.get_environment(env_name=name, backend="positional")
    wrapped = AutoResetWrapper(
        EpisodeWrapper(task, episode_length=1000, action_repeat=1)
    )
    return task.action_size, jax.jit(wrapped.reset), jax.jit(wrapped.step)


class PositionEnv(gym.Env):
    """Expose the position prefix while preserving Brax's auto-reset state."""

    def __init__(self, task):
        name, self.n = _CONTROL[task]
        actions, self._reset, self._step = _simulator(name)
        self.action_space = spaces.Box(-2.0, 2.0, (actions,))
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.n,))
        self.state = None

    def reset(self, *, seed=None, options=None):
        if seed is not None or self.state is None or not bool(self.state.done):
            key = jax.random.PRNGKey(0 if seed is None else seed)
            self.state = self._reset(jax.random.split(key)[1])
        return np.asarray(self.state.obs[: self.n], np.float32), {}

    def step(self, action):
        action = np.asarray(action, np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError("invalid action dimensions")
        self.state = self._step(self.state, jnp.clip(action, -2, 2))
        obs = np.asarray(self.state.obs[: self.n], np.float32)
        return obs, float(self.state.reward), bool(self.state.done), False, {}

    def get_state(self):
        leaves = jax.tree_util.tree_leaves(self.state)
        return {str(i): np.asarray(leaf) for i, leaf in enumerate(leaves)}

    def set_state(self, saved):
        if self.state is None:
            self.reset(seed=0)
        tree = jax.tree_util.tree_structure(self.state)
        self.state = tree.unflatten(
            [jnp.asarray(saved[str(i)]) for i in range(len(saved))]
        )


def make_env(task):
    """Build one task. Input and reward normalization live in the rollout stream."""
    if task in CONTROL_TASKS:
        return PositionEnv(task)
    if task in TASKS:
        return MemoryEnv(task)
    raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
