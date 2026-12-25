import numpy as np
import pytest

from photons import output_distribution, partition_states, period, q_marginals, qft
from theorems import (fock_states, marginals_by_period, obb_probability, optimality, prime_probability,
                      success_probability, suppression, uniformity)


def uniform(n, t):
    """The formula of Eq. 14: 1/t if k is a multiple of n/t, and 0 if not."""
    return [1 / t if k % (n // t) == 0 else 0 for k in range(n)]


def is_prime(n):
    return n > 1 and all(n % d for d in range(2, n))


# ------------------------------------------------------------------ zero-transmission laws


@pytest.mark.parametrize("modes, most", [(2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (3, 3), (4, 2)])
def test_suppression(modes, most):
    forbidden = suppression(modes, most)
    assert (1,) * modes in forbidden  # the ZTL: one photon in each mode
    assert max(forbidden.values()) < 1e-12


def test_one_different_photon_breaks_the_law():
    for n in range(2, 7):
        assert suppression(n)[(1,) * n] < 1e-12
        assert np.isclose(sum(q_marginals((0,) * (n - 1) + (1,))[1:]), 1 - 1 / n)


@pytest.mark.parametrize("modes, most", [(2, 3), (3, 2), (4, 1), (4, 2), (5, 1), (6, 1)])
def test_theorem_E_1(modes, most):
    result = uniformity(modes, most)
    assert {sum(state) == modes for state in result} == {True, False}  # n = m and also n != m
    for state, p in result.items():
        assert np.allclose(p, uniform(modes, period(state)))


# ------------------------------------------------------------------------ partition states


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_theorem_B_3(n):
    result = marginals_by_period(n)
    assert sorted(result) == [t for t in range(1, n + 1) if n % t == 0]
    for t, p in result.items():
        assert np.allclose(p, uniform(n, t))


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_theorem_B_2(n):
    result = obb_probability(n)
    assert len(result) == 2**n - n - 1  # choose the identical photons (2 ... n - 1 of them), or none
    assert np.allclose(list(result.values()), 1 - 1 / n)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_theorem_B_4(n):
    """One value for all the states if n is prime. For n = 4 and 6 the value depends on the period."""
    result = prime_probability(n)
    assert len(result) == len(partition_states(n)) - 1
    for labels, p in result.items():
        assert np.isclose(p, 1 - 1 / period(labels))
    assert np.allclose(list(result.values()), 1 - 1 / n) == is_prime(n)


# ----------------------------------------------------------------------------- optimality


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_the_qft_reaches_the_bound(n):
    assert np.isclose(success_probability(qft(n)), 1 - 1 / n)


@pytest.mark.parametrize("n, trials, steps", [(2, 5, 100), (3, 6, 400), (4, 2, 60)])
def test_no_search_beats_the_bound(n, trials, steps):
    history = optimality(n, trials, seed=1, steps=steps)
    assert history.shape == (trials, steps + 1)
    assert np.all(np.diff(history) >= 0)
    assert history.max() <= 1 - 1 / n + 1e-9
    if n < 4:
        assert history.max() > 1 - 1 / n - 1e-3  # and the best search arrives at the value of the QFT


def test_why_there_is_a_bound():
    """With one different photon, every output keeps at least 1/n of its probability for identical photons.

    This holds in any interferometer, also with empty modes, and it gives P_d - P_i <= 1 - 1/n.
    The argument is from Stanisic and Turner: the state with one different photon contains the
    identical one with weight 1/n.
    """
    rng = np.random.default_rng(0)
    for n, modes in ((2, 2), (2, 4), (3, 3), (3, 4), (4, 4)):
        for _ in range(5):
            u = np.linalg.qr(rng.normal(size=(modes, modes)) + 1j * rng.normal(size=(modes, modes)))[0]
            identical = output_distribution(u, (0,) * n)
            different = output_distribution(u, (0,) * (n - 1) + (1,))
            assert all(different[s] >= identical[s] / n - 1e-12 for s in identical)
            assert sum(max(different[s] - identical[s], 0) for s in identical) <= 1 - 1 / n + 1e-12


def test_fock_states():
    assert fock_states(2) == [(0, 1), (1, 0), (1, 1)]
    assert len(fock_states(3, most=2)) == 3**3 - 1
    assert (0, 0, 1, 1) not in uniformity(4)  # two photons in a period of four modes: gcd(2, 4) is not 1
