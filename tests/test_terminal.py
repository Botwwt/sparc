"""Terminal credit assignment, paired card streams and checkpoint integrity."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
pytest.importorskip("flax")


def test_terminal_streams():
    from experiments.cards import model, terminal

    seed = 45
    decks, uniforms = terminal.training_games(seed, 133)
    prefix, noise = model.sample_decks(terminal.TASK, "train", 126, seeds=(seed,))
    np.testing.assert_array_equal(decks[:126], prefix[:, 0])
    np.testing.assert_array_equal(uniforms[:126], noise[:, 0, 830])
    shorter, u = terminal.training_games(seed, 128)
    np.testing.assert_array_equal(shorter, decks[:128])
    np.testing.assert_array_equal(u, uniforms[:128])
    np.testing.assert_array_equal(np.sort(decks[-1]), np.arange(4).repeat(208))
    expected = np.random.default_rng(46000 + seed).random(7, dtype=np.float32)
    np.testing.assert_array_equal(uniforms[126:], expected)
    indices = np.asarray(terminal.tokens(decks[0]))
    assert len(indices) == 831 and indices[0] == decks[0, 0]
    np.testing.assert_array_equal(indices[1:], 4 + decks[0, 1:831])


def test_terminal_gradients():
    """Compare BPTT with an independent forward contraction at nonzero controls."""
    import jax.numpy as jnp
    from jax.experimental import enable_x64

    from experiments.cards import model, terminal

    @jax.jit
    def compare(p, deck, arm):
        law = jnp.where(arm < 6, arm, 0)
        (_, (actions, rewards, probs)), reverse = jax.value_and_grad(
            terminal.loss, has_aux=True
        )(p, arm, deck[None], jnp.array([0.375]))

        def step(carry, i):
            h, z = carry
            z = jnp.where((arm == 6) & (i == 815), jnp.zeros_like(z), z)
            observation = jax.nn.one_hot(deck[i], 4, dtype=p.dtype)
            x = model.features(observation, i == 0)
            return model.trace(p, law, (h, z), x)

        (h, z), _ = jax.lax.scan(step, model.zero(jnp.complex128), jnp.arange(831))
        z = jnp.where(arm == 7, jnp.zeros_like(z), z)
        forward = model.gradient(p, (h, z), actions[0], rewards[0])
        return forward, reverse, probs[0], model.policy(p, h)[0]

    rng = np.random.default_rng(18541)
    p = model.initialize(42).astype(float)
    p[model.H * model.LOCAL : model.CORE] = rng.normal(0, 0.16, 2 * (model.D + 1))
    deck = rng.permutation(np.arange(832) % 4)
    with enable_x64():
        for arm in range(len(terminal.ARMS)):
            forward, reverse, probs, reference = map(np.asarray, compare(p, deck, arm))
            np.testing.assert_allclose(probs, reference, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(reverse, forward, rtol=1e-8, atol=1e-10)
            opening = reverse[: model.H * model.LOCAL].reshape(model.H, model.LOCAL)
            first = opening[:, [5, 6, 7, 8, 13, 14, 15, 16]]
            assert bool(np.any(first)) == (arm < 6)
            assert bool(np.any(reverse[: model.CORE])) == (arm != 7)


def test_terminal_checkpoint(tmp_path, monkeypatch):
    from flax import serialization

    from experiments.cards import model, terminal

    terminal.run(tmp_path, "readout", 42, stop_after=1)
    with pytest.raises(ValueError, match="final checkpoint"):
        terminal.run(tmp_path, "readout", 42, test=True)
    with pytest.raises(ValueError, match="differs"):
        terminal.run(tmp_path, "current", 42, resume=True)
    terminal.run(tmp_path, "readout", 42, stop_after=2, resume=True)
    checkpoint = serialization.msgpack_restore(
        (tmp_path / "terminal.msgpack").read_bytes()
    )
    assert checkpoint["step"] == 2
    initial = model.initialize(42)
    pair, _ = terminal.train_chunk(
        (initial, terminal.OPTIMIZER.init(initial)),
        terminal.READOUT,
        *terminal.batches(*terminal.training_games(42, 8)),
    )
    restored = checkpoint["pair"]["0"]
    np.testing.assert_allclose(restored, pair[0], rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(restored[: model.CORE], initial[: model.CORE])
    assert np.any(restored[model.CORE :] != initial[model.CORE :])
    # Shorten the budget in this fixture to exercise final evaluation on CPU.
    monkeypatch.setattr(terminal, "UPDATES", 2)
    metrics = terminal.run(tmp_path, "readout", 42, stop_after=2, test=True)
    assert metrics["games"] == 256
    assert metrics["signed_payoff"] == 2 * metrics["accuracy"] - 1
    assert 0 <= metrics["expected_accuracy"] <= 1
