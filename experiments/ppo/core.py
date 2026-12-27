"""SPARC policy, action distributions and stored-trace PPO."""

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.core import bind

from sparc.initialization import decay_log_initializer, frequency_log_initializer
from sparc.networks import SPARCActorCritic
from sparc.training import RTRLConfig, create_rtrl_state


@dataclass(frozen=True)
class Config:
    task: str
    seed: int
    normalize: bool
    modes: int
    epochs: int
    learning_rate: float
    rollout_steps: int = 2048
    minibatches: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_weight: float = 0.5

    def __post_init__(self):
        if min(self.epochs, self.modes, self.rollout_steps, self.minibatches) < 1:
            raise ValueError(
                "Epochs, modes, rollout steps and minibatches must be positive"
            )
        if self.rollout_steps % self.minibatches:
            raise ValueError("Rollout steps must be divisible by minibatches")
        if not 0 <= self.seed < 2**32 or not 0 < self.learning_rate < np.inf:
            raise ValueError(
                "Use a 32-bit unsigned seed and positive finite learning rate"
            )

    @property
    def budget(self):
        return 2441 if self.normalize else 1953


def protocol(task, seed=42, **overrides):
    from .envs import CONTROL_TASKS, TASKS

    if task not in TASKS:
        raise ValueError(f"Unknown task {task}")
    control = task in CONTROL_TASKS
    defaults = {
        "modes": 192 if control else 64,
        "epochs": 4 if control else 10,
        "learning_rate": {"walker": 3e-5, "repeatfirst": 1e-3, "higherlower": 1e-5}.get(
            task, 1e-4
        ),
    }
    return Config(task, seed, control, **(defaults | overrides))


def initialize(config, env):
    space = env.action_space
    continuous = not hasattr(space, "n")
    size = int(np.prod(space.shape)) if continuous else int(space.n)
    model = SPARCActorCritic(size, config.modes, 64, 64, 64, continuous)
    carry = model.initial_carry(1)
    obs = jnp.zeros((1, *env.observation_space.shape), jnp.float32)
    key, _ = jax.random.split(jax.random.PRNGKey(config.seed))
    key, init = jax.random.split(key)
    params = model.init(init, carry, obs, jnp.ones(1, bool))["params"]
    # In the paired PPO experiments Flax derived the common initialization
    # keys from the reference actor's scope names. Keep those names only here.
    scope = bind({}, rngs={"params": init})
    encoder = scope.push("MLP_0").push("Dense_0")
    params["encoder"]["kernel"] = nn.initializers.lecun_normal()(
        encoder.make_rng(), params["encoder"]["kernel"].shape
    )
    for i, (name, gain) in enumerate(
        (
            ("policy_hidden", 2.0),
            ("policy_output", 0.01),
            ("value_hidden", 2.0),
            ("value_output", 1.0),
        )
    ):
        subkey = scope.push(f"Dense_{i}").make_rng()
        params[name]["kernel"] = nn.initializers.orthogonal(gain)(
            subkey, params[name]["kernel"].shape
        )
    cell = (
        scope.push("ExactRealTimeLinearRTULayer_0")
        .push("ExactRealTimeLinearRTU_0")
        .push("FwdExactLinearRTU_0")
    )
    recurrent = params["sparc"]
    shape = (1, config.modes)
    recurrent["decay_log"] = decay_log_initializer(0.0, 1.0)(cell.make_rng(), shape)[0]
    recurrent["frequency_log"] = frequency_log_initializer(6.28)(
        cell.make_rng(), shape
    )[0]
    decay = jnp.exp(recurrent["decay_log"])
    recurrent["write_log_gain"] = jnp.log(jnp.sqrt(1 - jnp.exp(-2 * decay)) + 1e-8)
    for i, name in enumerate(("content_real", "content_imag"), 1):
        subkey = cell.push(f"wx{i}").make_rng()
        recurrent[name] = nn.initializers.lecun_normal()(subkey, (64, config.modes))
    state = create_rtrl_state(
        model, params, RTRLConfig(config.learning_rate, gradient_clip=0.5)
    )
    return state, carry, key


def log_prob(outputs, action):
    policy = outputs["policy"]
    if "log_standard_deviation" in outputs:
        # Even a one-dimensional Gaussian has an event axis.
        log_std = outputs["log_standard_deviation"]
        residual = (action.reshape(policy.shape) - policy) * jnp.exp(-log_std)
        return -0.5 * jnp.sum(residual**2 + 2 * log_std + jnp.log(2 * jnp.pi), axis=-1)
    return jnp.take_along_axis(jax.nn.log_softmax(policy), action[:, None], axis=-1)[
        :, 0
    ]


@partial(jax.jit, static_argnums=(0,), static_argnames=("evaluation",))
def act(apply_fn, params, carry, observation, reset, key, *, evaluation=False):
    carry, outputs = apply_fn({"params": params}, carry, observation[None], reset[None])
    # The frozen-policy evaluator and the training collector use different
    # key schedules in the original implementation.
    if evaluation:
        key, sample, simulator = jax.random.split(key, 3)
    else:
        key, sample = jax.random.split(key)
        key, simulator = jax.random.split(key)
    policy = outputs["policy"]
    if "log_standard_deviation" in outputs:
        action = policy + jnp.exp(
            outputs["log_standard_deviation"]
        ) * jax.random.normal(sample, policy.shape)
    else:
        action = jax.random.categorical(sample, policy)
    return (
        carry,
        key,
        simulator,
        action[0],
        outputs["value"][0],
        log_prob(outputs, action)[0],
    )


class Transition(NamedTuple):
    incoming: tuple
    observation: jax.Array
    reset: jax.Array
    action: jax.Array
    value: jax.Array
    log_prob: jax.Array
    reward: jax.Array
    done: jax.Array


def advantages(reward, done, value, bootstrap, gamma, gae_lambda):
    def backward(carry, step):
        next_value, next_advantage = carry
        r, terminal, v = step
        discount = gamma * (1 - terminal)
        a = r - v + discount * (next_value + gae_lambda * next_advantage)
        return (v, a), a

    _, gae = jax.lax.scan(
        backward,
        (bootstrap, jnp.zeros_like(bootstrap)),
        (reward, done, value),
        reverse=True,
    )
    return gae


def loss(params, apply_fn, batch, advantage, target, config):
    # Every row starts at its own cached pre-observation state and traces.
    # The cell's custom VJP uses only the current input for encoder gradients.
    _, outputs = apply_fn(
        {"params": params}, batch.incoming, batch.observation, batch.reset
    )
    ratio = jnp.exp(log_prob(outputs, batch.action) - batch.log_prob)
    a = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    clipped = jnp.clip(ratio, 1 - config.clip, 1 + config.clip)
    policy_loss = -jnp.minimum(ratio * a, clipped * a).mean()
    value = outputs["value"]
    limited = batch.value + jnp.clip(value - batch.value, -config.clip, config.clip)
    value_loss = (
        0.5 * jnp.maximum((value - target) ** 2, (limited - target) ** 2).mean()
    )
    return policy_loss + config.value_weight * value_loss, (policy_loss, value_loss)


@partial(jax.jit, static_argnums=(0,))
def update(config, state, batch, bootstrap, key):
    gae = advantages(
        batch.reward,
        batch.done,
        batch.value,
        bootstrap,
        config.gamma,
        config.gae_lambda,
    )
    target = gae + batch.value

    def minibatch(train_state, indices):
        data = jax.tree.map(lambda x: x[indices], batch)
        (_, (policy, value)), grad = jax.value_and_grad(loss, has_aux=True)(
            train_state.params,
            train_state.apply_fn,
            data,
            gae[indices],
            target[indices],
            config,
        )
        return train_state.apply_gradients(grads=grad), {
            "policy_loss": policy,
            "value_loss": value,
            "gradient_norm": optax.global_norm(grad),
        }

    def epoch(carry, _):
        train_state, rng = carry
        rng, shuffle = jax.random.split(rng)
        order = jax.random.permutation(shuffle, config.rollout_steps)
        train_state, metrics = jax.lax.scan(
            minibatch, train_state, order.reshape(config.minibatches, -1)
        )
        return (train_state, rng), metrics

    (state, key), metrics = jax.lax.scan(
        epoch, (state, key), None, length=config.epochs
    )
    return state, key, jax.tree.map(jnp.mean, metrics)
