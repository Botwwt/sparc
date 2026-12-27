"""CPU regressions for the JAX sequence and online interfaces."""

import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
np = pytest.importorskip("numpy")
pytest.importorskip("flax")
pytest.importorskip("optax")

from sparc import SPARCRTRLCell, SPARCSequenceLayer
from sparc.recurrence import recurrent_step


@pytest.fixture(scope="module")
def inputs():
    with jax.default_device(jax.devices("cpu")[0]):
        yield jax.random.normal(jax.random.PRNGKey(0), (2, 5, 3), dtype=jnp.float32)


def _parameters(model, *args):
    params = model.init(jax.random.PRNGKey(1), *args)["params"]
    # The default zeros would leave both write responses untested.
    return {
        **params,
        "phase_controller": jnp.array([0.2, -0.1, 0.3, 0.1], jnp.float32),
        "retention_controller": jnp.array([-0.3, 0.1, 0.2, -0.1], jnp.float32),
        "write_phase_response": jnp.full_like(params["write_phase_response"], 0.4),
        "write_retention_response": jnp.full_like(
            params["write_retention_response"], -0.3
        ),
    }


def _assert_close(actual, expected, name=""):
    np.testing.assert_allclose(
        actual, expected, rtol=2e-5, atol=3e-6, equal_nan=False, err_msg=name
    )


def test_sequence_layer_matches_serial_recurrence(inputs):
    layer = SPARCSequenceLayer(model_width=3, modes=5)
    params = _parameters(layer, inputs)
    actual = layer.apply({"params": params}, inputs)

    state = jnp.zeros((inputs.shape[0], layer.modes), jnp.complex64)
    expected = []
    for x in inputs.swapaxes(0, 1):
        state = recurrent_step(params, state, x)
        readout = (
            state.real @ params["readout_real"].T
            - state.imag @ params["readout_imag"].T
        )
        expected.append(readout + params["skip"] * x)
    _assert_close(actual, jnp.stack(expected, axis=1))


@pytest.mark.parametrize("activation", ["tanh", "linear"])
def test_rtrl_matches_full_unroll_with_partial_reset(inputs, activation):
    cell = SPARCRTRLCell(
        modes=5, content_activation=activation, output_activation="linear"
    )
    carry = cell.initial_carry(inputs.shape[0], inputs.shape[-1])
    resets = jnp.zeros(inputs.shape[:2], dtype=bool).at[1, 3].set(True)
    params = _parameters(cell, carry, inputs[:, 0], resets[:, 0])

    # Only the last step is differentiated online. Earlier steps supply the traces.
    for t in range(inputs.shape[1] - 1):
        carry, _ = cell.apply({"params": params}, carry, inputs[:, t], resets[:, t])

    def online_loss(p, last):
        _, y = cell.apply({"params": p}, carry, last, resets[:, -1])
        return jnp.sum((y - 0.25) ** 2)

    def unrolled_loss(p, last):
        state = jnp.zeros_like(carry[0])
        sequence = inputs.at[:, -1].set(last)
        for t in range(sequence.shape[1]):
            state = jnp.where(resets[:, t, None], 0, state)
            state = recurrent_step(p, state, sequence[:, t], activation)
        y = jnp.concatenate([state.real, state.imag], axis=-1)
        return jnp.sum((y - 0.25) ** 2)

    args = (params, inputs[:, -1])
    loss, (grads, dx) = jax.value_and_grad(online_loss, argnums=(0, 1))(*args)
    reference = jax.value_and_grad(unrolled_loss, argnums=(0, 1))
    ref_loss, (ref_grads, ref_dx) = reference(*args)
    _assert_close(loss, ref_loss)
    _assert_close(dx, ref_dx)
    for name in params:
        _assert_close(grads[name], ref_grads[name], name)
