"""The cyclic interferometer of Pont et al., Phys. Rev. X 12, 031033 (2022), the reference method.

It has 2n modes and two layers of balanced beam splitters. One photon enters each odd mode
1, 3, ..., 2n - 1. A run is useful if every pair of outputs (2,3), (4,5), ..., (2n,1) gets one photon.
"""

import numpy as np

from protocol import example_state, runs_in_simulation, simulate_qft


def cyclic_interferometer(n, phase):
    """2n x 2n matrix: beam splitters (1,2)(3,4)..., a phase on mode 1, beam splitters (2,3)...(2n,1)."""
    modes = 2 * n
    layers = []
    for first in (0, 1):
        layer = np.zeros((modes, modes), dtype=complex)
        for a in range(first, modes, 2):
            b = (a + 1) % modes
            layer[[a, a, b, b], [a, b, a, b]] = np.array([1, 1j, 1j, 1]) / np.sqrt(2)
        layers.append(layer)
    return layers[1] @ np.diag([np.exp(1j * phase)] + [1] * (modes - 1)) @ layers[0]


def input_columns(n, phase):
    """The columns of the modes that receive a photon: this goes into photons.output_distribution."""
    return cyclic_interferometer(n, phase)[:, ::2]


def event_sign(pattern):
    """+1 or -1 for a useful output (the sign of its fringe), 0 for any other output."""
    n = len(pattern) // 2
    even_modes = pattern[1::2]
    odd_modes = pattern[2::2] + pattern[:1]
    if any(a + b != 1 for a, b in zip(even_modes, odd_modes)):
        return 0
    return (-1) ** (n + sum(even_modes))


def cyclic_probability(n, c1, phase, sign=None):
    """Probability of one useful output (Eq. C5). By default, the output with all photons in odd modes."""
    sign = (-1) ** n if sign is None else sign
    return (1 + sign * c1 * np.cos(phase)) / 2 ** (2 * n - 1)


def class_probabilities(n, c1, phase):
    """Total probability of the outputs with sign +1, with sign -1, and of the runs to discard."""
    plus, minus = (2 ** (n - 1) * cyclic_probability(n, c1, phase, sign) for sign in (1, -1))
    return np.array([plus, minus, 1 - plus - minus])


def sample_cyclic(n, c1, phases, runs, seed):
    """Counts of the +1 and -1 outputs at each phase, with the given runs per phase."""
    rng = np.random.default_rng(seed)
    return np.array([rng.multinomial(runs, class_probabilities(n, c1, a))[:2] for a in phases])


def estimate_cyclic(counts, phases):
    """c1 and its statistical error: least squares fit of (plus - minus) = (plus + minus) c1 cos(phase)."""
    plus, minus = np.transpose(counts)
    total, cos = plus + minus, np.cos(phases)
    weight = np.sum(total * cos**2)
    c1 = np.sum((plus - minus) * cos) / weight
    return c1, np.sqrt(np.sum(total * cos**2 * (1 - (c1 * cos) ** 2))) / weight


def simulate_cyclic(n, c1, runs, repeats, seed):
    """c1 estimates of many experiments at phase 0, the best phase, with all 2^n useful outputs."""
    counts = np.random.default_rng(seed).multinomial(runs, class_probabilities(n, c1, 0), size=repeats)
    plus, minus = counts[:, 0], counts[:, 1]
    return (plus - minus) / np.maximum(plus + minus, 1)


def compare(n, c1=0.8, error=0.05, confidence=0.995, repeats=20000):
    """Runs that both methods need in simulated experiments on the same state, for the same goal."""
    goal = (c1, error, confidence)
    state = example_state(n, c1)
    qft = runs_in_simulation(lambda runs, seed: simulate_qft(state, runs, repeats, seed), *goal)
    cyclic = runs_in_simulation(lambda runs, seed: simulate_cyclic(n, c1, runs, repeats, seed), *goal)
    return qft, cyclic
