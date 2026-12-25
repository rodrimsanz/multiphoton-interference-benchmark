import numpy as np
import pytest

from cyclic import (compare, cyclic_interferometer, cyclic_probability, estimate_cyclic, event_sign,
                    input_columns, sample_cyclic, simulate_cyclic)
from photons import output_distribution, partition_states, period, q_value, qft
from protocol import (bound_divisors, bound_totient, divisors, estimate, estimate_prime, example_state,
                      period_matrix, period_weights, pseudo_inverse, q_probabilities, run_variance,
                      runs_needed_cyclic, runs_needed_qft, sample_patterns, sample_q, simulate_qft,
                      standard_error, variance_factor)


def random_state(n, seed):
    """A random mixture of all the partition states of n photons."""
    states = partition_states(n)
    return dict(zip(states, np.random.default_rng(seed).dirichlet(np.ones(len(states)))))


# ------------------------------------------------------------------------------ QFT protocol


def test_closed_form_is_the_pseudo_inverse():
    for n in range(2, 40):
        a = period_matrix(n)
        assert np.linalg.matrix_rank(a) == len(divisors(n))
        assert np.allclose(pseudo_inverse(n), np.linalg.pinv(a))


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_exact_probabilities_give_all_the_period_weights(n):
    state = random_state(n, seed=n)
    weights = pseudo_inverse(n) @ q_probabilities(state)
    for t, found in zip(divisors(n), weights):
        assert np.isclose(found, sum(w for labels, w in state.items() if period(labels) == t))


@pytest.mark.parametrize("n", [3, 4])
def test_detector_patterns_give_the_same_c1(n):
    """Full photon simulation: sample the detectors, then compute Q from every pattern."""
    seen = sample_patterns(qft(n), example_state(n, 0.7), 20000, seed=1)
    q_values = np.repeat([q_value(s) for s in seen], list(seen.values()))
    assert abs(estimate(q_values, n) - 0.7) < 5 * standard_error(q_values, n)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 12, 30])
def test_estimate_from_a_finite_experiment(n):
    for c1 in (0.3, 0.8):
        q_values = sample_q(example_state(n, c1), 20000, seed=n)
        assert abs(estimate(q_values, n) - c1) < 5 * standard_error(q_values, n)
        assert np.isclose(sum(period_weights(q_values, n).values()), 1)
        if len(divisors(n)) == 2:
            assert np.isclose(estimate(q_values, n), estimate_prime(q_values, n))


def test_prime_formula_fails_for_non_prime_n():
    """Two groups of photons with period 2 give Q = 0 half of the time, so n = 4 needs the pseudo-inverse."""
    q_values = sample_q({(0, 0, 0, 0): 0.5, (0, 1, 0, 1): 0.5}, 20000, seed=0)
    assert abs(estimate(q_values, 4) - 0.5) < 0.05
    assert estimate_prime(q_values, 4) > 0.6


@pytest.mark.parametrize("n", [4, 5, 6])
def test_statistical_error(n):
    state, runs = random_state(n, seed=0), 400
    estimates = simulate_qft(state, runs, 20000, seed=1)
    assert np.isclose(runs * np.var(estimates), run_variance(state), rtol=0.05)
    error = standard_error(sample_q(state, 50000, seed=2), n)
    assert np.isclose(error, np.sqrt(run_variance(state) / 50000), rtol=0.05)


def test_variance_stays_below_the_bounds():
    for n in range(2, 40):
        one_q_per_divisor = [n // g % n for g in divisors(n)]
        assert np.isclose(variance_factor(n), sum(pseudo_inverse(n)[0][one_q_per_divisor] ** 2))
        assert run_variance(example_state(n, 0.5)) <= variance_factor(n)
    for n in range(2, 416):
        assert variance_factor(n) <= bound_totient(n) <= bound_divisors(n)


def test_number_of_runs():
    """The large prime limit of Fig. 2 is about 1200 runs, and the promised confidence is reached."""
    assert 1190 < runs_needed_qft(199, 0.05) < 1220
    for n in (4, 5, 6):
        estimates = simulate_qft(example_state(n, 0.5), round(runs_needed_qft(n, 0.05)), 5000, seed=n)
        assert np.mean(abs(estimates - 0.5) <= 0.05) >= 0.995


# ------------------------------------------------------------------- cyclic interferometer


@pytest.mark.parametrize("n", [2, 3, 4])
def test_cyclic_fringe_against_the_photon_simulation(n):
    """Eq. C5 for every partition state, and for all the 2^n outputs with one photon per pair."""
    for phase in (0, 0.7, 2):
        u = cyclic_interferometer(n, phase)
        assert np.allclose(u @ u.conj().T, np.eye(2 * n))
        for labels in partition_states(n):
            c1 = float(period(labels) == 1)
            p = output_distribution(input_columns(n, phase), labels)
            assert np.isclose(p[(1, 0) * n], cyclic_probability(n, c1, phase))
            useful = {s: event_sign(s) for s in p if event_sign(s)}
            assert len(useful) == 2**n
            assert all(np.isclose(p[s], cyclic_probability(n, c1, phase, sign)) for s, sign in useful.items())
            assert np.isclose(sum(p[s] for s in useful), 2 / 2**n)


def test_estimate_cyclic():
    phases = np.linspace(0, 2 * np.pi, 9)
    for n in (2, 4, 7):
        c1, error = estimate_cyclic(sample_cyclic(n, 0.8, phases, 20000, seed=n), phases)
        assert abs(c1 - 0.8) < 5 * error < 0.2


def test_estimate_cyclic_from_detector_patterns():
    phases = (0, np.pi / 3, np.pi)
    counts = []
    for i, phase in enumerate(phases):
        seen = sample_patterns(input_columns(3, phase), example_state(3, 0.7), 5000, seed=i)
        counts.append([sum(k for s, k in seen.items() if event_sign(s) == sign) for sign in (1, -1)])
    c1, error = estimate_cyclic(counts, phases)
    assert abs(c1 - 0.7) < 5 * error < 0.2


@pytest.mark.parametrize("n", [2, 3, 5, 6])
def test_both_methods_with_the_same_goal(n):
    """Same state, error and confidence. The simulated runs stay below the guaranteed ones."""
    qft_runs, cyclic_runs = compare(n, c1=0.8, error=0.05)
    assert qft_runs < runs_needed_qft(n, 0.05)
    assert qft_runs < cyclic_runs < runs_needed_cyclic(n, 0.05)
    for estimates in (simulate_qft(example_state(n, 0.8), qft_runs, 20000, seed=100),
                      simulate_cyclic(n, 0.8, cyclic_runs, 20000, seed=100)):
        assert abs(np.mean(abs(estimates - 0.8) <= 0.05) - 0.995) < 0.003
