"""Protocol of the paper: send n photons through the QFT many times, note the Q values, estimate c1.

A mixed state is a dictionary {labels: weight}, with the labels of photons.py. Its c1 is the
weight of (0, ..., 0). The simulated experiments have no loss and perfect photon counting.
"""

import math

import numpy as np

from photons import mixture, output_distribution, q_marginals_theorem

# ------------------------------------------------------------------------ number theory


def divisors(n):
    return [d for d in range(1, n + 1) if n % d == 0]


def prime_factors(n):
    """Distinct primes that divide n."""
    return [p for p in divisors(n)[1:] if len(divisors(p)) == 2]


def totient(n):
    """How many of the numbers 1 ... n share no factor with n."""
    return sum(math.gcd(k, n) == 1 for k in range(1, n + 1))


def mobius(n):
    """0 if a square divides n, else +1 or -1 for an even or odd number of primes."""
    primes = prime_factors(n)
    return (-1) ** len(primes) if math.prod(primes) == n else 0


# ------------------------------------------------------------------- simulated experiment


def example_state(n, c1):
    """c1 of the identical state. The rest is shared by one odd photon and one state per period."""
    others = {(0,) * (n - 1) + (1,)} | {tuple(i % t for i in range(n)) for t in divisors(n)[1:]}
    return {(0,) * n: c1} | {labels: (1 - c1) / len(others) for labels in sorted(others)}


def q_probabilities(weights):
    """P(Q = k) of a mixed state, from Theorem III.1. Weights that do not add up to 1 are rescaled."""
    p = np.clip(mixture(weights, q_marginals_theorem), 0, None)
    return p / p.sum()


def sample_q(weights, runs, seed):
    """Q values seen in an experiment on a mixed state."""
    p = q_probabilities(weights)
    return np.random.default_rng(seed).choice(len(p), size=runs, p=p)


def sample_patterns(unitary, weights, runs, seed):
    """{detector pattern: times seen}, from the full photon simulation. Only for a few photons."""
    total = {}
    for labels, weight in weights.items():
        for pattern, p in output_distribution(unitary, labels).items():
            total[pattern] = total.get(pattern, 0.0) + weight * p
    p = np.array(list(total.values()))
    counts = np.random.default_rng(seed).multinomial(runs, p / p.sum())
    return {pattern: int(count) for pattern, count in zip(total, counts) if count}


# ---------------------------------------------------------------------------- estimators


def estimate_prime(q_values, n):
    """c1 from the fraction of runs with Q != 0 (Eq. 18). For prime n."""
    return 1 - np.mean(np.asarray(q_values) != 0) / (1 - 1 / n)


def period_matrix(n):
    """A[Q, j] = P(Q) for a state whose period is the j-th divisor of n (Eq. 21)."""
    return np.array([[(q % (n // t) == 0) / t for t in divisors(n)] for q in range(n)])


def pseudo_inverse(n):
    """Moore-Penrose inverse of the period matrix, in closed form (Eq. C9)."""
    inverse = np.zeros((len(divisors(n)), n))
    for q in range(n):
        g = n // math.gcd(n, q)
        for i, t in enumerate(divisors(n)):
            if g % t == 0:
                inverse[i, q] = t * mobius(g // t) / totient(g)
    return inverse


def period_weights(q_values, n):
    """{period t: estimated total weight of the states with that period} (Eq. C8)."""
    frequencies = np.bincount(q_values, minlength=n) / len(q_values)
    return dict(zip(divisors(n), pseudo_inverse(n) @ frequencies))


def estimate(q_values, n):
    """c1 for any n: the weight of period 1. The same as estimate_prime when n is prime."""
    return period_weights(q_values, n)[1]


def standard_error(q_values, n):
    """Statistical error of estimate(q_values, n): it is an average of one number per run."""
    return np.std(pseudo_inverse(n)[0][q_values], ddof=1) / math.sqrt(len(q_values))


def simulate_qft(weights, runs, repeats, seed):
    """c1 estimates of many independent experiments, each with the given number of runs."""
    p = q_probabilities(weights)
    return np.random.default_rng(seed).multinomial(runs, p, size=repeats) @ pseudo_inverse(len(p))[0] / runs


# ------------------------------------------------------------------------ number of runs


def run_variance(weights):
    """Exact N * Var[c1] of the estimator for one given mixed state."""
    p = q_probabilities(weights)
    score = pseudo_inverse(len(p))[0]
    return p @ score**2 - (p @ score) ** 2


def variance_factor(n):
    """N * Var[c1] if every measured probability has variance 1/N, the bound of the paper (Eq. C12)."""
    return math.prod(1 + 1 / (p - 1) ** 2 for p in prime_factors(n))


def bound_totient(n):
    """First bound on the variance factor, n^2 / phi(n)^2 (Eq. C12)."""
    return (n / totient(n)) ** 2


def bound_divisors(n):
    """Second bound, the square of the number of divisors (Eq. C13)."""
    return len(divisors(n)) ** 2


def hoeffding(error, confidence=0.995):
    """Runs that fix one probability to +- error with the given confidence."""
    return math.log(2 / (1 - confidence)) / (2 * error**2)


def runs_needed_qft(n, error, confidence=0.995):
    """Runs that guarantee the error on c1 with the QFT, as in Fig. 2 of the paper."""
    return bound_totient(n) * hoeffding(error, confidence)


def runs_needed_cyclic(n, error, confidence=0.995):
    """The same rule for the cyclic interferometer (Eq. C7). In the useful runs, 1 of every 2^(n-1),
    a run adds +2^(n-1) or -2^(n-1) to the average that gives c1: a range of 2^n, squared."""
    return 4.0**n * hoeffding(error, confidence)


def runs_in_simulation(simulate, c1, error, confidence=0.995, rounds=8):
    """Runs for which simulated experiments really reach the error with the given confidence.

    simulate(runs, seed) returns the c1 estimates of many experiments. The errors shrink as
    1 / sqrt(runs), so every round corrects the number of runs with a new set of experiments.
    """
    history = [1000]
    for seed in range(rounds):
        spread = np.quantile(abs(simulate(history[-1], seed) - c1), confidence)
        history.append(math.ceil(history[-1] * (spread / error) ** 2))
    return round(np.mean(history[-5:]))
