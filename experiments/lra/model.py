"""Masked LRA encoder with the SPARC parameter order used for paired initialization."""

import math

import jax
import jax.numpy as jnp
from flax import linen as nn

from sparc.initialization import (
    content_initializer,
    decay_log_initializer,
    frequency_log_initializer,
    matrix_initializer,
    readout_initializer,
    write_log_gain_initializer,
)
from sparc.training.bptt import associative_states

from .data import TASKS


class Recurrence(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x):
        # Preserve the paired study's Flax paths, initializer order and transposed
        # content matrices so the seed also fixes the common readout and skip.
        d = self.width
        theta = self.param("theta_log", frequency_log_initializer(2 * math.pi), (d,))
        nu = self.param("nu_log", decay_log_initializer(0.9, 0.999), (d,))
        gain = self.param("gamma_log", write_log_gain_initializer, nu, theta)
        b_re = self.param("B_re", content_initializer(d), (d, d))
        b_im = self.param("B_im", content_initializer(d), (d, d))
        c_re = self.param("C_re", readout_initializer(d), (d, d))
        c_im = self.param("C_im", readout_initializer(d), (d, d))
        skip = self.param("D", matrix_initializer(1.0), (d,))
        phase = self.param("phase_control", nn.initializers.zeros, (d + 1, 1))
        retention = self.param("retention_control", nn.initializers.zeros, (d + 1, 1))
        wp = self.param("write_phase_response", nn.initializers.zeros, (d,))
        wr = self.param("write_retention_response", nn.initializers.zeros, (d,))

        augmented = jnp.concatenate((x, jnp.ones_like(x[..., :1])), -1)
        p, r = jnp.tanh(augmented @ phase), jnp.tanh(augmented @ retention)
        decay = jnp.exp(nu)
        effective = decay * jnp.exp(math.log(16) * r)
        angle = jnp.exp(theta) - jnp.expm1(-effective) * (math.pi / 2) * p
        pole = jnp.exp(-effective + 1j * angle)
        ratio = jnp.sqrt(jnp.expm1(-2 * effective) / jnp.expm1(-2 * decay))
        gate = 2 * jax.nn.sigmoid(p * wp + r * wr)
        content = jnp.tanh(x @ b_re.T) + 1j * jnp.tanh(x @ b_im.T)
        states = associative_states(pole, jnp.exp(gain) * ratio * gate * content)
        return jnp.real(states @ (c_re + 1j * c_im).T) + skip * x


class Core(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x):
        return Recurrence(self.width, name="recurrence")(x)


class Block(nn.Module):
    width: int

    @nn.compact
    def __call__(self, x, deterministic):
        hidden = Core(self.width, name="core")(nn.LayerNorm(name="norm")(x))
        dropout = nn.Dropout(0.1, broadcast_dims=(1,), name="dropout")
        hidden = dropout(nn.gelu(hidden), deterministic=deterministic)
        value = nn.Dense(self.width, name="glu_value")(hidden)
        gate = nn.sigmoid(nn.Dense(self.width, name="glu_gate")(hidden))
        return x + dropout(value * gate, deterministic=deterministic)


class Encoder(nn.Module):
    vocabulary: int
    width: int
    layers: int

    @nn.compact
    def __call__(self, inputs, lengths, deterministic):
        if self.vocabulary:
            x = nn.Embed(
                self.vocabulary,
                self.width,
                embedding_init=nn.initializers.normal(1 / math.sqrt(self.width)),
                name="token_embedding",
            )(inputs.astype(jnp.int32))
        else:
            pixels = inputs[..., None].astype(jnp.float32) / 127.5 - 1.0
            x = nn.Dense(self.width, name="input_projection")(pixels)
        mask = (jnp.arange(inputs.shape[-1]) < lengths[:, None])[..., None]
        x = x * mask
        for i in range(self.layers):
            x = Block(self.width, name=f"layer_{i}")(x, deterministic) * mask
        x = nn.LayerNorm(name="final_norm")(x)
        return (x * mask).sum(axis=1) / jnp.maximum(lengths[:, None], 1)


class Classifier(nn.Module):
    task: str
    width: int = 256
    layers: int = 4

    @nn.compact
    def __call__(self, inputs, lengths, *, deterministic=True):
        spec = TASKS[self.task]
        encoder = Encoder(spec.vocabulary, self.width, self.layers, name="encoder")
        pooled = encoder(
            inputs.reshape(-1, inputs.shape[-1]), lengths.reshape(-1), deterministic
        )
        if self.task == "retrieval":
            pair = pooled.reshape(-1, 2, self.width)
            a, b = pair[:, 0], pair[:, 1]
            features = jnp.concatenate((a, b, a * b, a - b), axis=-1)
            pooled = nn.gelu(nn.Dense(self.width, name="retrieval_hidden")(features))
        return nn.Dense(spec.classes, name="decoder")(pooled)
