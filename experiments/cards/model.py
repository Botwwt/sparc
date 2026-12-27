"""Single-layer card policy with analytic, compressed RTRL sensitivities."""

from functools import partial

import jax
import jax.numpy as j
import numpy as np
import optax

# Each mode has LOCAL mode-specific derivatives. The final 2*(D+1)
# columns track the two shared affine projections before summing over modes.
D, H = 8, 16
LOCAL = 2 * D + 5
CORE = H * LOCAL + 2 * (D + 1)
NPARAM = CORE + 4 * (2 * H + 1)
NZ = LOCAL + 2 * (D + 1)
SEEDS = tuple(range(42, 52))
LAWS = ("current", "log", "fixed", "square", "unit", "train_off")
# Number of decks, draws, unscored prefix (lag), training games.
PLAN = {
    "RepeatFirstEasy": (1, 51, 0, 2048),
    "RepeatFirstMedium": (8, 415, 0, 252),
    "RepeatFirstHard": (16, 831, 0, 126),
    "RepeatPreviousEasy": (1, 52, 4, 2048),
    "RepeatPreviousMedium": (2, 104, 32, 1365),
    "RepeatPreviousHard": (3, 156, 64, 1069),
}
OFFSETS = {"train": 10000, "monitor": 20000, "test": 30000}
BASE_LR = 0.001
ENTROPY = 0.02
TX = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(BASE_LR, eps=1e-8))
L16 = np.log(16.0)
PI2 = np.pi / 2


@partial(jax.jit, static_argnames=("decks",))
def shuffle(keys, decks=16):
    """Independently permute the four cyclically dealt suits for each key."""
    suits = j.arange(52 * decks, dtype=j.int32) % 4
    return jax.vmap(lambda key: jax.random.permutation(key, suits))(keys)


def sample_decks(name, stream, n, seeds=SEEDS):
    """Generate paired arrays with axes (games, seeds, cards)."""
    cards, uniforms = [], []
    for seed in seeds:
        offset = OFFSETS[stream] + seed
        keys = jax.random.split(jax.random.PRNGKey(offset), n)
        deals = np.asarray(shuffle(keys, PLAN[name][0]))
        cards.append(deals)
        uniforms.append(
            np.random.default_rng(offset + 5000).random(deals.shape, dtype=np.float32)
        )
    return np.stack(cards, axis=1), np.stack(uniforms, axis=1)


def initialize(seed):
    rng = np.random.default_rng(seed)
    nu = np.r_[rng.uniform(0.003, 0.01, 4), rng.uniform(0.06, 0.22, 12)]
    theta = np.r_[rng.uniform(0.001, 0.01, 4), (np.arange(12) + 0.5) * np.pi / 12]
    local = np.column_stack(
        (
            np.log(nu),
            np.log(theta),
            0.5 * np.log(-np.expm1(-2 * nu)),
            np.ones((H, 2)),
            rng.normal(0, 1 / np.sqrt(2 * D), (H, 2 * D)),
        )
    )
    heads = np.column_stack(
        (rng.normal(0, 1 / np.sqrt(2 * H), (4, 2 * H)), np.zeros(4))
    )
    w = np.r_[local.ravel(), np.zeros(2 * (D + 1)), heads.ravel()]
    return w.astype(np.float32)


def unpack(p):
    return (
        p[: H * LOCAL].reshape(H, LOCAL),
        p[H * LOCAL : CORE].reshape(2, D + 1),
        p[CORE:].reshape(4, 2 * H + 1),
    )


def zero(dtype=j.complex64):
    return j.zeros(H, dtype), j.zeros((H, NZ), dtype)


def features(observation, start):
    return j.concatenate((observation * start, observation * (1 - start)))


def coefficients(p, law, x):
    """Compute the transition, write, phase proposal, gain and derivative inputs."""
    w, u, _ = unpack(p)
    aug = j.concatenate((x, j.ones((1,), x.dtype)))
    ph, ra = j.tanh(j.sum(u * aug[None, :], -1))
    d = PI2 * ph
    nu, theta = j.exp(w[:, 0]), j.exp(w[:, 1])
    alpha = nu * j.exp(L16 * ra)
    rho = j.exp(-alpha)
    cur = -j.expm1(-alpha)
    base = -j.expm1(-nu)
    gain = j.where(
        law == 0,
        cur,
        j.where(
            law == 1,
            alpha,
            j.where(
                law == 2,
                base,
                j.where(
                    law == 3,
                    cur * cur,
                    j.where(law == 4, j.ones_like(nu), j.zeros_like(nu)),
                ),
            ),
        ),
    )
    a = j.exp(-alpha + 1j * (theta + gain * d))
    a2 = -j.expm1(-2 * alpha)
    n2 = -j.expm1(-2 * nu)
    gate = 2 * jax.nn.sigmoid(ph * w[:, 3] + ra * w[:, 4])
    scale = j.exp(w[:, 2]) * j.sqrt(a2 / n2) * gate
    cr = j.tanh(j.sum(w[:, 5 : 5 + D] * x[None, :], -1))
    ci = j.tanh(j.sum(w[:, 5 + D :] * x[None, :], -1))
    b = scale * (cr + 1j * ci)
    return (a, b, d, gain), (
        w,
        aug,
        ph,
        ra,
        nu,
        theta,
        alpha,
        rho,
        cur,
        a2,
        n2,
        gate,
        scale,
        cr,
        ci,
    )


def local_terms(p, law, h, x):
    """Direct Jacobian J, holding the incoming state fixed. Last two blocks are shared."""
    (a, b, d, gain), details = coefficients(p, law, x)
    w, aug, ph, ra, nu, theta, alpha, rho, cur, a2, n2, gate, scale, cr, ci = details
    old = a * h
    # d gain / d log alpha through the input-dependent effective decay.
    ag = j.where(
        law == 0,
        alpha * rho,
        j.where(
            law == 1, alpha, j.where(law == 3, 2 * cur * alpha * rho, j.zeros_like(nu))
        ),
    )
    # The fixed gain still depends on the trainable base decay.
    base_grad = j.where(law == 2, nu * j.exp(-nu), ag)
    an = alpha * j.exp(-2 * alpha) / a2
    bn = nu * j.exp(-2 * nu) / n2
    gl = 1 - gate / 2
    local = j.stack(
        (
            old * (-alpha + 1j * d * base_grad) + b * (an - bn),
            1j * theta * old,
            b,
            b * gl * ph,
            b * gl * ra,
        ),
        -1,
    )
    wr = scale * (1 - cr * cr)
    wi = 1j * scale * (1 - ci * ci)
    dp = (old * (1j * PI2 * gain) + b * gl * w[:, 3]) * (1 - ph * ph)
    dr = (old * L16 * (-alpha + 1j * d * ag) + b * (L16 * an + gl * w[:, 4])) * (
        1 - ra * ra
    )
    J = j.concatenate(
        (
            local,
            wr[:, None] * x[None, :],
            wi[:, None] * x[None, :],
            dp[:, None] * aug[None, :],
            dr[:, None] * aug[None, :],
        ),
        -1,
    )
    return old + b, a, J, d, gain


def trace(p, law, carry, x):
    h, z = carry
    new, a, J, d, _ = local_terms(p, law, h, x)
    return (new, a[:, None] * z + J), d


def policy(p, h):
    head = unpack(p)[2]
    y = j.concatenate((h.real, h.imag, j.ones((1,), h.real.dtype)))
    scores = j.sum(head * y[None, :], axis=-1)
    lp = jax.nn.log_softmax(scores)
    return j.exp(lp), lp, y


def sample(probs, u):
    return j.minimum(j.sum(u >= j.cumsum(probs)), 3).astype(j.int32)


def output_gradient(p, h, action, reward):
    pi, lp, y = policy(p, h)
    target = (reward > 0).astype(p.dtype)
    coeff = (target - 0.25) * (pi - jax.nn.one_hot(action, 4, dtype=p.dtype))
    coeff = coeff + ENTROPY * pi * (lp - j.sum(pi * lp))
    out = coeff[:, None] * y[None, :]
    g = j.sum(coeff[:, None] * unpack(p)[2], axis=0)
    return g[:H] + 1j * g[H : 2 * H], out


def contract(z, q):
    r = z.real * q.real[:, None] + z.imag * q.imag[:, None]
    return j.concatenate((r[:, :LOCAL].reshape(-1), j.sum(r[:, LOCAL:], axis=0)))


def gradient(p, carry, action, reward):
    h, z = carry
    q, out = output_gradient(p, h, action, reward)
    return j.concatenate((contract(z, q), out.reshape(-1)))


def objective(p, h, action, reward):
    pi, lp, _ = policy(p, h)
    return -((reward > 0).astype(p.dtype) - 0.25) * lp[action] + ENTROPY * j.sum(
        pi * lp
    )


def update(pair, grad):
    p, s = pair
    delta, s = TX.update(grad, s, p)
    # Scale log-frequency updates after Adam, leaving its moment estimates unchanged.
    mask = j.arange(NPARAM)
    mult = j.where((mask < H * LOCAL) & (mask % LOCAL == 1), 0.1, 1.0)
    return (p + mult * delta, s)
