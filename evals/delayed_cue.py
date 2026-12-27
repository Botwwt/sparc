"""Delayed supervision for one isolated write: measured directional memory and gradients.
Only the initial observation contains the bit. Later distractors drive the original SPARC
layer. The binary embedding only occurs once, to identify credit to that particular write.
"""

import json

import numpy as np
import torch

from .trace_check import SEEDS, A, C, H, instance, output_file

TS = [2**k for k in range(1, 15)]


def reverse(e, bit, lam, w, window=None):
    """Backpropagate through all steps or only the terminal window."""
    length = len(w) + 1
    cue = torch.tensor(e, requires_grad=True)
    state = bit * cue
    for t, (m, w_t) in enumerate(
        zip(
            torch.from_numpy(lam).unbind(),
            torch.from_numpy(w).unbind(),
        ),
        2,
    ):
        if window and t == length - window + 1:
            state = state.detach().requires_grad_(True)
        state = m * state + w_t
    loss = 0.5 * (state.real.sum() / np.sqrt(H) - bit) ** 2
    (adj,) = torch.autograd.grad(loss, cue, allow_unused=True)
    return np.zeros_like(e) if adj is None else adj.numpy()


def run(seed):
    params, x, _ = instance(seed)
    ln, lf, beta, s, v, B, F, phase, retention = params
    nu = np.exp(ln)
    theta = np.exp(lf)
    # Cue is encoded in a directly differentiable write. Distractors follow from step 2.
    rng = np.random.default_rng(100 + seed)
    e = np.exp(1j * rng.uniform(-np.pi, np.pi, H)) / np.sqrt(H)
    bit = rng.choice([-1.0, 1.0])
    aug = np.c_[x[1:], np.ones(len(x) - 1)]
    r, p = np.tanh(aug @ retention)[:, None], np.tanh(aug @ phase)[:, None]
    a = nu * np.exp(C * r)
    rho = np.exp(-a)
    lam = np.exp(-a + 1j * (theta + (1 - rho) * A * p))
    gain = (
        np.exp(beta)
        * np.sqrt(np.expm1(-2 * a) / np.expm1(-2 * nu))
        * 2
        / (1 + np.exp(-s * p - v * r))
    )
    w = gain * (np.tanh(x[1:] @ B.T) + 1j * np.tanh(x[1:] @ F.T))
    h, other = bit * e, -bit * e
    z = np.full(H, bit, dtype=complex)
    out = []
    for i, (multiplier, u) in enumerate(zip(lam, w), 2):
        h, other = multiplier * h + u, multiplier * other + u
        z = multiplier * z
        if i not in TS:
            continue
        # Same distractors, opposite first observation: divide out initial separation.
        transfer = np.abs((h - other) / (2 * e))
        np.testing.assert_allclose(transfer, np.abs(z), atol=1e-12, rtol=0)
        local = np.full(H, (h.real.sum() / np.sqrt(H) - bit) / np.sqrt(H))
        g = local * np.conj(z)

        args = (e, bit, lam[: i - 1], w[: i - 1])
        full, cut = reverse(*args), reverse(*args, window=16)
        err = np.linalg.norm(g - full) / np.linalg.norm(full)
        if not err < 1e-10:
            raise ArithmeticError(f"Gradient mismatch at length {i}")
        np.testing.assert_array_equal(cut, full if i <= 16 else np.zeros_like(full))
        row = {
            "seed": seed,
            "length": i,
            "retained": transfer.tolist(),
            "rel_error": err,
        }
        for key, grad in [("rtrl", g), ("bptt", full), ("truncated", cut)]:
            row[key] = float(np.linalg.norm(grad) / np.linalg.norm(local))
        out.append(row)
    return out


if __name__ == "__main__":
    report = output_file(__doc__, "delayed_cue.json")
    torch.set_num_threads(1)
    rows = [r for seed in SEEDS for r in run(seed)]
    for t in TS:
        print(
            t,
            " ".join(
                str(round(np.median([r[k] for r in rows if r["length"] == t]), 6))
                for k in ["rtrl", "bptt", "truncated"]
            ),
        )
    print("Worst RTRL relative error", max(r["rel_error"] for r in rows))
    report.write_text(json.dumps(rows, indent=2) + "\n")
