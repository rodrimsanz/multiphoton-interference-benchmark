"""Partly distinguishable photons in a linear interferometer.

One photon enters each mode. A partition state is a tuple of labels, one per photon: photons
with the same label are identical and photons with different labels are fully distinguishable.
(0, 0, 0) is three identical photons, (0, 1, 2) three classical particles.
Modes are numbered 1 ... m, and equation numbers refer to the paper, arXiv:2601.10289v1.
"""

import itertools
import math
from functools import lru_cache

import numpy as np


def qft(m):
    """Matrix of the quantum Fourier transform interferometer (Eq. 6)."""
    k = np.arange(m)
    return np.exp(2j * np.pi * np.outer(k, k) / m) / np.sqrt(m)


def permanent(matrix):
    """Glynn's formula: an average over the signs +1 and -1 of the rows, with the first sign fixed."""
    signs = np.array(list(itertools.product([1], *[(1, -1)] * (len(matrix) - 1))))
    return np.mean(signs.prod(axis=1) * (signs @ matrix).prod(axis=1))


# ------------------------------------------------------------------------- input states


def partition_states(n):
    """All partition states of n photons, starting with the fully indistinguishable one."""
    states = [(0,)]
    for _ in range(n - 1):
        states = [s + (k,) for s in states for k in range(max(s) + 2)]
    return states


def period(state):
    """Smallest t such that a shift by t modes changes nothing (labels or occupation numbers)."""
    return next(t for t in range(1, len(state) + 1) if state[t:] + state[:t] == state)


# ---------------------------------------------------------------- output distributions


def output_patterns(photons, modes):
    """All the ways to place identical photons in the modes, as occupation tuples."""
    for places in itertools.combinations_with_replacement(range(modes), photons):
        yield tuple(places.count(mode) for mode in range(modes))


def fock_distribution(unitary, occupation):
    """{output pattern: probability} for identical photons, occupation[i] of them in input i + 1 (Eq. A20)."""
    modes = range(len(unitary))
    inputs = np.repeat(modes, occupation)
    distribution = {}
    for pattern in output_patterns(len(inputs), len(unitary)):
        amplitude = permanent(unitary[np.ix_(np.repeat(modes, pattern), inputs)])
        distribution[pattern] = abs(amplitude) ** 2 / math.prod(map(math.factorial, (*occupation, *pattern)))
    return distribution


def output_distribution(unitary, labels):
    """{output pattern: probability} for a partition state (Eq. 11). Photon i enters mode i + 1.

    Every register interferes on its own, and the detectors only see the total.
    """
    modes, inputs = unitary.shape
    if len(labels) > inputs:
        raise ValueError(f"{len(labels)} photons do not fit in {inputs} input modes")
    if not np.allclose(unitary.conj().T @ unitary, np.eye(inputs)):
        raise ValueError("the matrix of the interferometer is not unitary")
    total = {(0,) * modes: 1.0}
    for register in sorted(set(labels)):
        occupation = [int(x == register) for x in labels] + [0] * (modes - len(labels))
        combined = {}
        for b, q in fock_distribution(unitary, occupation).items():
            for a, p in total.items():
                pattern = tuple(x + y for x, y in zip(a, b))
                combined[pattern] = combined.get(pattern, 0.0) + p * q
        total = combined
    return total


# --------------------------------------------------------------------------- Q-values


def q_value(pattern):
    """Sum of the mode numbers of all the photons, modulo the number of modes (Eq. 7)."""
    return sum(mode * count for mode, count in enumerate(pattern, start=1)) % len(pattern)


@lru_cache(maxsize=None)
def fock_marginals(occupation):
    """P(Q = k) after the QFT for identical photons, by adding up the output distribution."""
    p = np.zeros(len(occupation))
    for pattern, probability in fock_distribution(qft(len(occupation)), occupation).items():
        p[q_value(pattern)] += probability
    return p


def q_marginals(labels):
    """P(Q = k) after the QFT for a partition state: the Q-values of the registers add up (Eq. B18)."""
    n = len(labels)
    total = np.eye(n)[0]
    for register in set(labels):
        own = fock_marginals(tuple(int(x == register) for x in labels))
        total = np.array([sum(total[j] * own[(k - j) % n] for j in range(n)) for k in range(n)])
    return total


def q_marginals_theorem(labels):
    """P(Q = k) after the QFT from Theorem III.1: no permanents.

    The product in Eq. 13 is 1 if a shift by j modes sends every photon to an identical one, and 0 if not.
    The sum over j is an inverse discrete Fourier transform.
    """
    unchanged = [labels[j:] + labels[:j] == labels for j in range(len(labels))]
    return np.fft.ifft(unchanged).real


def mixture(weights, function):
    """Average of function(labels) over a mixed state {labels: weight} (Eq. 1)."""
    return sum(w * function(labels) for labels, w in weights.items())
