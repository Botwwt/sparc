"""Evaluate Theorem 1 on one mode and construct an attaining perturbation."""

import argparse
import json

import numpy as np


def suffix(values):
    """Sum over steps strictly after k, for k = 0, ..., T."""
    return np.r_[np.cumsum(values[::-1])[::-1], 0.0]


def worst_case(rho, gain, epsilon):
    """Return the maximum operator displacement and a phase proposal error."""
    rho = np.asarray(rho, dtype=np.float64)
    gain = np.asarray(gain, dtype=np.float64)
    if rho.ndim != 1 or not rho.size or gain.shape != rho.shape:
        raise ValueError("rho and gain must be nonempty vectors of the same length")
    if not np.all((rho > 0) & (rho < 1)) or not np.isfinite(gain).all():
        raise ValueError("require 0 < rho < 1 and finite gains")
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")

    # b[k] is the longest turn for write k. One set of increments attains
    # these turns simultaneously, even when older paths reach half a turn.
    b = np.minimum(epsilon * suffix(np.abs(gain)), np.pi)
    error = np.divide(-np.diff(b), gain, out=np.zeros_like(gain), where=gain != 0)
    log_m = 2 * suffix(np.log(rho))
    weights = np.exp(log_m[1:]) * (1 - rho**2)
    chord = 2 * np.sin(b[1:] / 2)
    return float(np.sqrt(weights @ (chord**2))), error


def transfer(rho, phase):
    """Construct the row K directly from the complex transitions."""
    transitions = rho * np.exp(1j * phase)
    products = np.cumprod(np.r_[transitions[1:], 1.0][::-1])[::-1]
    return np.sqrt(1 - rho**2) * products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--epsilon", type=float, default=0.2)
    args = parser.parse_args()
    if args.length < 1 or not np.isfinite(args.epsilon) or args.epsilon < 0:
        parser.error("expected a positive length and a finite, nonnegative epsilon")

    # Follow a mode over one lifetime, holding its total log decay at one.
    rho = np.full(args.length, np.exp(-1 / args.length))
    results = {}
    for name, gain in {
        "current": 1 - rho,
        "log": -np.log(rho),
        "square": (1 - rho) ** 2,
        "unit": np.ones_like(rho),
    }.items():
        maximum, error = worst_case(rho, gain, args.epsilon)
        measured = np.linalg.norm(transfer(rho, gain * error) - transfer(rho, 0))
        np.testing.assert_allclose(measured, maximum, atol=1e-10)
        if name == "current" and maximum > args.epsilon / np.sqrt(2) + 1e-10:
            raise ArithmeticError("SPARC exceeded the uniform bound")
        results[name] = {
            "max_displacement": maximum,
            "radians_per_unit_proposal": float(gain.sum()),
        }
    print(json.dumps({**vars(args), "rules": results}, indent=2))


if __name__ == "__main__":
    main()
