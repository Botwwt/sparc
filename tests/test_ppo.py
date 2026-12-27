"""Stored PPO tests use a deterministic simulator without optional environments."""

from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
serialization = pytest.importorskip("flax.serialization")
pytest.importorskip("optax")

from experiments.ppo.core import Config, advantages, initialize, log_prob
from experiments.ppo.eval import evaluate
from experiments.ppo.rollout import Stream, collect
from experiments.ppo.train import final_score, train


class Toy:
    observation_space = SimpleNamespace(shape=(2,))
    action_space = SimpleNamespace(shape=(1,), low=-0.4, high=0.4)

    def reset(self, seed):
        self.t = 0
        self.x = float((seed or 0) % 7)
        return np.array([self.x, self.t]), {}

    def get_state(self):
        return {"t": self.t, "x": self.x}

    def set_state(self, state):
        self.t = state["t"]
        self.x = state["x"]

    def step(self, action):
        assert action.shape == (1,) and abs(action[0]) <= np.float32(0.4)
        self.t += 1
        self.x += float(action[0])
        return np.array([self.x, self.t]), self.x, False, self.t == 3, {}


def test_resume_mid_episode(tmp_path):
    cfg = Config("toy", 42, True, 3, 1, 1e-4, 4, 2)
    path = tmp_path / "resumed"
    train(cfg, Toy(), path, 1)
    with (path / "rollouts.jsonl").open("a") as log:
        log.write('{"uncommitted":')
    result = train(cfg, Toy(), path, 2, resume=True)
    assert result["optimizer_steps"] == 4
    assert result["final_100_rollout_mean_return"] is None
    train(cfg, Toy(), tmp_path / "direct", 2)
    assert (path / "rollouts.jsonl").read_bytes() == (
        tmp_path / "direct" / "rollouts.jsonl"
    ).read_bytes()
    saved = serialization.msgpack_restore((path / "checkpoint.msgpack").read_bytes())
    direct = serialization.msgpack_restore(
        (tmp_path / "direct" / "checkpoint.msgpack").read_bytes()
    )
    for restored, expected in zip(
        jax.tree.leaves(saved), jax.tree.leaves(direct), strict=True
    ):
        np.testing.assert_array_equal(restored, expected)
    assert evaluate(saved, Toy(), 2) == evaluate(saved, Toy(), 2)


def test_cache_contains_incoming_state_and_traces():
    cfg = Config("toy", 42, True, 3, 1, 1e-4, 4, 2)
    env = Toy()
    state, carry, key = initialize(cfg, env)
    batch, _, _, _, _ = collect(Stream(env, cfg), state, carry, key)
    np.testing.assert_array_equal(batch.reset, [True, False, False, True])
    np.testing.assert_array_equal(batch.done, [False, False, True, False])
    # Batched one-step replay at collection weights must reproduce both the
    # cached policy likelihoods and the incoming traces for the next rows.
    outgoing, outputs = state.apply_fn(
        {"params": state.params}, batch.incoming, batch.observation, batch.reset
    )
    np.testing.assert_allclose(
        log_prob(outputs, batch.action), batch.log_prob, atol=2e-6
    )
    np.testing.assert_allclose(outputs["value"], batch.value, atol=2e-6)
    for actual, expected in zip(
        jax.tree.leaves(outgoing), jax.tree.leaves(batch.incoming), strict=True
    ):
        np.testing.assert_allclose(actual[:-1], expected[1:], atol=2e-6)


def test_advantage_reset_and_scalar_event():
    a = advantages(
        np.ones(3, np.float32),
        np.array([False, True, False]),
        np.zeros(3, np.float32),
        np.float32(2),
        0.5,
        1.0,
    )
    np.testing.assert_allclose(a, [1.5, 1.0, 2.0])
    outputs = {"policy": np.zeros((3, 1)), "log_standard_deviation": np.zeros(1)}
    x = np.arange(3, dtype=np.float32)
    np.testing.assert_allclose(log_prob(outputs, x), -0.5 * (x**2 + np.log(2 * np.pi)))
    discrete = log_prob({"policy": np.zeros((3, 2))}, np.array([0, 1, 1]))
    np.testing.assert_allclose(discrete, -np.log(2))


def test_final_score_weights_rollouts_equally():
    rows = [
        {"completed_episode_count": n, "completed_episode_return_sum": n * n}
        for n in range(1, 102)
    ]
    assert final_score(rows) == 51.5
