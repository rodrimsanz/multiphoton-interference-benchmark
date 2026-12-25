"""The theorems of the paper, checked by exact simulation for small photon numbers.

One function per result. Each one returns the simulated numbers, and tests/test_theorems.py
compares them with the formulas. Equation and theorem numbers refer to arXiv:2601.10289v1.
Theorem III.1 (also called B.1) is photons.q_marginals_theorem, and its simulation is photons.q_marginals.
"""

import itertools
import math
from collections import Counter

import numpy as np

from photons import fock_marginals, output_distribution, partition_states, period, q_marginals


def fock_states(modes, most=1):
    """All inputs of identical photons with at most `most` photons per mode, without the vacuum."""
    return [s for s in itertools.product(range(most + 1), repeat=modes) if any(s)]


def suppression(modes, most=1):
    """Zero-transmission laws (Eqs. 8 and 9): {occupation: probability of the forbidden outputs}.

    For t-periodic identical photons, every output with Q different from 0 mod m/t is forbidden.
    The case (1, 1, ..., 1) has t = 1: only Q = 0 is allowed. States with t = m have no forbidden outputs.
    """
    forbidden = {}
    for state in fock_states(modes, most):
        if period(state) < modes:
            step = modes // period(state)
            forbidden[state] = sum(p for k, p in enumerate(fock_marginals(state)) if k % step)
    return forbidden


def uniformity(modes, most=1):
    """Theorem E.1: {occupation: P(Q = k)} for t-periodic identical photons, n_t per period, gcd(n_t, t) = 1.

    The number of photons and the number of modes can be different here.
    """
    return {state: fock_marginals(state) for state in fock_states(modes, most)
            if math.gcd(sum(state[:period(state)]), period(state)) == 1}


def marginals_by_period(n):
    """Theorem B.3 (Eq. 14): {period t: P(Q = k)}.

    All the partition states are simulated. States with the same period must give the same numbers.
    """
    result = {}
    for labels in partition_states(n):
        simulated = q_marginals(labels)
        assert np.allclose(simulated, result.setdefault(period(labels), simulated))
    return result


def obb_probability(n):
    """Theorem B.2: {labels: P(Q != 0)} for one group of identical photons plus one or more single photons."""
    result = {}
    for labels in partition_states(n)[1:]:
        groups = sum(size > 1 for size in Counter(labels).values())
        if groups <= 1:
            result[labels] = 1 - q_marginals(labels)[0]
    return result


def prime_probability(n):
    """Theorem B.4: {labels: P(Q != 0)} for every partition state except the indistinguishable one.

    For prime n all the values are equal. For other n they depend on the period.
    """
    return {labels: 1 - q_marginals(labels)[0] for labels in partition_states(n)[1:]}


# ------------------------------------------------- Theorems III.2 and B.5: optimality


def success_probability(unitary):
    """Largest P_s = P_d - P_i that a set of outputs can have with this interferometer (Section III D 1).

    P_i is the probability of the set for n identical photons, and P_d with one distinguishable photon.
    The best set contains every output that is more likely with the distinguishable photon.
    """
    n = len(unitary)
    identical = output_distribution(unitary, (0,) * n)
    different = output_distribution(unitary, (0,) * (n - 1) + (1,))
    return sum(max(different[s] - identical[s], 0) for s in identical)


def nearby(unitary, size, rng):
    """A random interferometer close to the given one. The QR decomposition makes the matrix unitary again."""
    noise = rng.normal(size=unitary.shape) + 1j * rng.normal(size=unitary.shape)
    return np.linalg.qr(unitary + size * noise)[0]


def optimality(n, trials, seed, steps=400):
    """Theorem B.5: searches for an interferometer better than the QFT. A row is a search, a column is a step.

    Each search starts from a random interferometer and keeps the random changes that increase the success
    probability. This illustrates the bound 1 - 1/n, it does not prove it: the paper takes the bound from
    Stanisic and Turner, Phys. Rev. A 98, 043839 (2018).
    """
    rng = np.random.default_rng(seed)
    history = np.zeros((trials, steps + 1))
    for row in history:
        unitary, size = nearby(np.zeros((n, n)), 1, rng), 1
        row[0] = success_probability(unitary)
        for step in range(steps):
            candidate = nearby(unitary, size, rng)
            row[step + 1] = max(row[step], success_probability(candidate))
            if row[step + 1] > row[step]:
                unitary, size = candidate, 1.5 * size
            else:
                size = 0.9 * size
    return history
