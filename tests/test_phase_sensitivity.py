"""Check sharpness against explicitly multiplied complex transitions."""

import numpy as np
import pytest

from evals.phase_sensitivity import transfer, worst_case


@pytest.mark.parametrize("epsilon", [0.0, 0.05, 1.5, 5.0])
def test_attainment(epsilon):
    rng = np.random.default_rng(12)
    rho = rng.uniform(0.6, 1, 35)
    phase = rng.normal(size=rho.size)
    for gain in (rng.choice([-0.5, 0.0, 0.3], rho.size), 1 - rho):
        maximum, error = worst_case(rho, gain, epsilon)
        assert np.max(np.abs(error)) <= epsilon + 1e-12
        baseline = transfer(rho, phase)
        displaced = transfer(rho, phase + gain * error)
        np.testing.assert_allclose(
            np.linalg.norm(displaced - baseline), maximum, atol=1e-12
        )
    assert maximum <= epsilon / np.sqrt(2) + 1e-12


def test_only_write_has_no_subsequent_rotation():
    assert worst_case([0.9], [1.0], 0.2)[0] == 0
