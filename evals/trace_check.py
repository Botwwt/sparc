"""A CPU check of the SPARC core. Run with Python, NumPy and PyTorch.
A hand-derived, streamed complex trace is compared to autograd through a
serial rollout and through a balanced tree of affine maps. No task data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

D, H = 8, 16
LENGTHS = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
SEEDS = (11, 23, 37, 53, 71)
C, A = np.log(16.0), np.pi / 2


def instance(seed):
    rng = np.random.default_rng(seed)
    rand = rng.standard_normal
    nu = 1 / np.geomspace(16, 65536, H)
    weights = [
        np.log(nu),
        np.log(rng.uniform(0.01, 2, H)),
        0.5 * np.log(-np.expm1(-2 * nu)),
        0.3 * rand(H),
        0.3 * rand(H),
        rand((H, D)) / np.sqrt(D),
        rand((H, D)) / np.sqrt(D),
        0.12 * rand(D + 1),
        0.12 * rand(D + 1),
    ]
    x = rand((max(LENGTHS), D))
    target = rand(H) + 1j * rand(H)
    return weights, x, target


def forward_diff(weights, x, target, resets=()):
    ln, lf, b, s, v, B, F, phase, retention = weights
    nu, theta = np.exp(ln), np.exp(lf)
    gain0 = np.exp(b) / np.sqrt(-np.expm1(-2 * nu))
    h = np.zeros(H, complex)
    Z = np.zeros((H, 4 * D + 7), complex)
    results = {}
    for t, xt in enumerate(x, 1):
        if t in resets:
            Z.fill(0)
            h.fill(0)
        aug = np.append(xt, 1.0)
        p, r = np.tanh(aug @ phase), np.tanh(aug @ retention)
        a = nu * np.exp(C * r)
        rho = np.exp(-a)
        lam = np.exp(-a + 1j * (theta + (1 - rho) * A * p))
        sig = 1 / (1 + np.exp(-s * p - v * r))
        gain = gain0 * np.sqrt(-np.expm1(-2 * a)) * (2 * sig)
        re, im = np.tanh(B @ xt), np.tanh(F @ xt)
        w = gain * (re + 1j * im)
        old = lam * h
        h = old + w
        da = old * a * (-1 + 1j * rho * A * p)
        dw = w * a / np.expm1(2 * a)
        dz = w * (1 - sig)
        Z *= lam[:, None]
        Z[:, 0] += da + dw - w * nu / np.expm1(2 * nu)
        Z[:, 1] += old * 1j * theta
        Z[:, 2] += w
        Z[:, 3] += dz * p
        Z[:, 4] += dz * r
        Z[:, 5 : 5 + D] += (gain * (1 - re * re))[:, None] * xt
        Z[:, 5 + D : 5 + 2 * D] += (1j * gain * (1 - im * im))[:, None] * xt
        dp = (old * 1j * (1 - rho) * A + dz * s) * (1 - p * p)
        dr = (C * (da + dw) + dz * v) * (1 - r * r)
        Z[:, 5 + 2 * D : 6 + 3 * D] += dp[:, None] * aug
        Z[:, 6 + 3 * D :] += dr[:, None] * aug
        if t in LENGTHS:
            g = (np.conjugate(h - target)[:, None] * Z).real
            results[t] = np.concatenate(
                [
                    g[:, :5].T.ravel(),
                    g[:, 5 : 5 + D].ravel(),
                    g[:, 5 + D : 5 + 2 * D].ravel(),
                    g[:, 5 + 2 * D :].sum(axis=0),
                ]
            )
    return results


def reverse_diff(weights, x, target, tree=False, resets=()):
    tensors = [torch.tensor(z, requires_grad=True) for z in weights]
    ln, lf, b, s, v, B, F, phase, retention = tensors
    X = torch.from_numpy(x)
    aug = torch.cat((X, torch.ones_like(X[:, :1])), 1)
    p = (aug @ phase).tanh()[:, None]
    r = (aug @ retention).tanh()[:, None]
    nu = ln.exp()
    a = nu * (C * r).exp()
    lam = torch.exp(-a + 1j * (lf.exp() + (1 - (-a).exp()) * A * p))
    if resets:
        mask = torch.ones_like(a)
        mask[[k - 1 for k in resets if k <= len(x)]] = 0
        lam = mask * lam
    gain = b.exp() * (torch.expm1(-2 * a) / torch.expm1(-2 * nu)).sqrt()
    u = (X @ B.T).tanh() + 1j * (X @ F.T).tanh()
    w = gain * (2 * torch.sigmoid(s * p + v * r)) * u
    if tree:
        if len(x) < 1 or len(x) & (len(x) - 1):
            raise ValueError("The balanced scan needs a power of two inputs")
        while len(w) > 1:
            w, lam = lam[1::2] * w[::2] + w[1::2], lam[1::2] * lam[::2]
        h = w[0]
    else:
        h = torch.zeros_like(w[0])
        for a_t, w_t in zip(lam.unbind(), w.unbind()):
            h = a_t * h + w_t
    loss = 0.5 * (h - torch.from_numpy(target)).abs().square().sum()
    grads = torch.autograd.grad(loss, tensors)
    return np.concatenate([t.numpy().ravel() for t in grads])


def output_file(description, default):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output", type=Path, default=Path("runs/diagnostics") / default
    )
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def main():
    report = output_file(__doc__, "trace_check.json")
    torch.set_num_threads(1)
    out = []
    for seed in SEEDS:
        weights, x, target = instance(seed)
        for resets in [(), (37, 149, 1025)]:
            series = forward_diff(weights, x, target, resets)
            for t, g in series.items():
                b = reverse_diff(weights, x[:t], target, False, resets)
                a = reverse_diff(weights, x[:t], target, True, resets)

                def err(y, b=b):
                    return float(np.linalg.norm(y - b) / np.linalg.norm(b))

                row = {
                    "seed": seed,
                    "length": t,
                    "resets": bool(resets),
                    "rtrl": err(g),
                    "tree": err(a),
                    "norm": float(np.linalg.norm(b)),
                }
                if not (max(row["rtrl"], row["tree"]) < 1e-9 and row["norm"] > 0):
                    raise ArithmeticError(
                        f"Inconsistent gradients for seed {seed} at length {t}"
                    )
                out.append(row)
    for reset in [False, True]:
        print(
            "Resets",
            reset,
            {
                k: max(r[k] for r in out if r["resets"] == reset)
                for k in ["rtrl", "tree"]
            },
        )
    data = {"D": D, "H": H, "entries": H * (4 * D + 7), "results": out}
    report.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
