"""Numerical checks for the per-draw SPARC card games."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("optax")
pytest.importorskip("flax")

from experiments.cards import model as m
from experiments.cards import online


def test_rtrl_matches_reverse_for_each_gain():
    weights = m.initialize(42)
    weights[m.H * m.LOCAL : m.CORE] = np.random.default_rng(2).normal(
        0, 0.2, 2 * (m.D + 1)
    )
    weights = jnp.asarray(weights)
    inputs = jax.nn.one_hot(jnp.array([2, 4, 5, 6, 7, 4]), 8)
    action, reward = jnp.array(2), jnp.array(1.0)

    def compare(law):
        def loss(p):
            def step(h, x):
                (a, b, _, _), _ = m.coefficients(p, law, x)
                return a * h + b, None

            h, _ = jax.lax.scan(step, m.zero()[0], inputs)
            return m.objective(p, h, action, reward)

        end, _ = jax.lax.scan(
            lambda carry, x: m.trace(weights, law, carry, x), m.zero(), inputs
        )
        return m.gradient(weights, end, action, reward), jax.grad(loss)(weights)

    actual, expected = jax.jit(jax.vmap(compare))(jnp.arange(len(m.LAWS)))
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-6)
    # Disabling adaptive rotation leaves a phase-head gradient via the write gate.
    assert np.linalg.norm(actual[-1, m.H * m.LOCAL : m.H * m.LOCAL + m.D + 1]) > 1e-6


def test_deals_and_budgets():
    for task, (decks, length, lag, budget) in m.PLAN.items():
        cards, u = m.sample_decks(task, "train", 2, (42,))
        assert cards.shape == u.shape == (2, 1, decks * 52)
        assert np.all(np.sort(cards, axis=-1) == np.arange(4).repeat(13 * decks))
        assert length == decks * 52 - int(lag == 0)
        assert round((98304 if lag else 104448) / (length - lag)) == budget


def test_resume_and_paired_evaluation(tmp_path):
    args = {
        "task": "RepeatPreviousEasy",
        "episodes": 2,
        "seeds": (42,),
        "laws": ("current", "train_off"),
        "eval_episodes": 2,
        "monitor_episodes": 1,
    }
    assert online.run(**args, output=tmp_path, stop_after=1)["games"] == 1
    resumed = online.run(**args, output=tmp_path, resume=True)
    assert resumed["updates_per_policy"] == 2 * 48
    assert resumed["conditions"] == ["current", "train_off", "switch_off"]
    assert resumed == online.run(**args, output=tmp_path, eval_only=True)
    assert resumed == online.run(**args, output=tmp_path / "fresh")
    with np.load(tmp_path / "returns.npz") as rows:
        np.testing.assert_array_equal(rows["monitor_games"], [0, 1, 2])
        np.testing.assert_array_equal(rows["monitor"][0, 0], rows["monitor"][0, 1])
