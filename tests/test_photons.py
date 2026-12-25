import itertools
import math

import numpy as np
import pytest

from photons import (fock_distribution, mixture, output_distribution, output_patterns, partition_states,
                     period, permanent, q_marginals, q_marginals_theorem, q_value, qft)


def random_interferometer(m, seed):
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)))[0]


def q_from_patterns(distribution, n):
    """P(Q = k) by adding up the probabilities of all the outputs."""
    return [sum(p for s, p in distribution.items() if q_value(s) == k) for k in range(n)]


# --------------------------------------------------------------------- matrices and states


def test_qft():
    assert np.allclose(qft(2), np.array([[1, 1], [1, -1]]) / np.sqrt(2))
    assert np.isclose(qft(5)[2, 4], np.exp(2j * np.pi * 8 / 5) / np.sqrt(5))
    for m in range(1, 9):
        assert np.allclose(qft(m) @ qft(m).conj().T, np.eye(m))


def test_permanent_against_the_definition():
    rng = np.random.default_rng(0)
    for n in range(1, 6):
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        definition = sum(math.prod(a[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        assert np.isclose(permanent(a), definition)


def test_partition_states():
    """There is one state for every way to split n photons into groups: the Bell numbers."""
    for n, bell in zip(range(1, 8), (1, 2, 5, 15, 52, 203, 877)):
        states = partition_states(n)
        assert len(states) == len(set(states)) == bell
        assert states[0] == (0,) * n


def test_period():
    assert period((1, 0, 0, 1, 0, 0)) == 3
    assert period((0, 1, 0, 2, 0, 1, 0, 2)) == 4  # the example of Eq. A12
    for n in range(1, 8):
        assert period((0,) * n) == 1
        assert period(tuple(range(n))) == n
        for labels in partition_states(n):
            groups = [tuple(x == group for x in labels) for group in set(labels)]
            assert period(labels) == math.lcm(*map(period, groups))  # Definition A.6


# ----------------------------------------------------------------- output distributions


def test_hong_ou_mandel():
    """Two identical photons never leave a balanced beam splitter by different sides."""
    assert np.isclose(output_distribution(qft(2), (0, 0))[(1, 1)], 0)
    assert np.isclose(output_distribution(qft(2), (0, 1))[(1, 1)], 0.5)


def brute_force(unitary, labels, pattern):
    """Eq. A15 (Tichy): two sums over all the permutations, with the distinguishability matrix."""
    n = len(labels)
    m = unitary[np.repeat(range(len(pattern)), pattern)]
    total = 0
    for a, b in itertools.product(itertools.permutations(range(n)), repeat=2):
        if all(labels[a[j]] == labels[b[j]] for j in range(n)):
            total += math.prod(m[j, a[j]] * m[j, b[j]].conj() for j in range(n))
    return total / math.prod(map(math.factorial, pattern))


@pytest.mark.parametrize("n, modes", [(2, 2), (2, 4), (3, 3), (3, 4)])
def test_output_distribution_against_brute_force(n, modes):
    u = random_interferometer(modes, seed=n + modes)
    for labels in partition_states(n):
        p = output_distribution(u, labels)
        assert set(p) == set(output_patterns(n, modes))
        assert np.isclose(sum(p.values()), 1)
        assert all(np.isclose(p[s], brute_force(u, labels, s)) for s in p)


def test_fully_distinguishable_photons_are_classical():
    """Eq. A21: the permanent of the matrix of single-photon probabilities."""
    u = random_interferometer(5, seed=3)
    p = output_distribution(u, tuple(range(5)))
    assert np.isclose(p[(1,) * 5], permanent(abs(u) ** 2))


@pytest.mark.parametrize("occupation", [(1, 1, 1), (2, 1, 0), (0, 3, 1), (1, 0, 1, 1)])
def test_identical_photons_against_perceval(occupation):
    """The interferometer is random, so this also checks which index is the input and which the output."""
    pcvl = pytest.importorskip("perceval")
    u = random_interferometer(len(occupation), seed=5)
    p = fock_distribution(u, occupation)
    simulator = pcvl.Simulator(pcvl.SLOSBackend())
    simulator.set_circuit(pcvl.Unitary(pcvl.Matrix(u)))
    reference = {tuple(s): q for s, q in simulator.probs(pcvl.BasicState(list(occupation))).items()}
    assert all(np.isclose(p[s], reference.get(s, 0)) for s in p)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_partition_states_against_perceval(n):
    pcvl = pytest.importorskip("perceval")
    for u in (qft(n), random_interferometer(n, seed=n)):
        simulator = pcvl.Simulator(pcvl.SLOSBackend())
        simulator.set_circuit(pcvl.Unitary(pcvl.Matrix(u)))
        for labels in partition_states(n):
            state = pcvl.BasicState("|" + ",".join(f"{{{x}}}" for x in labels) + ">")
            reference = {tuple(s): q for s, q in simulator.probs(state).items()}
            p = output_distribution(u, labels)
            assert all(np.isclose(p[s], reference.get(s, 0)) for s in p)


# ----------------------------------------------------------------------------- Q-values


def test_q_value():
    assert q_value((2, 1, 0, 1)) == 0  # the example of the paper: photons in modes 1, 1, 2, 4
    assert q_value((3, 0, 0)) == q_value((1, 1, 1)) == 0
    assert q_value((2, 0, 1)) == 2
    assert [q_value(s) for s in ((1, 0, 0), (0, 1, 0), (0, 0, 1))] == [1, 2, 0]  # the modes are 1, 2, 3


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_q_marginals_against_the_full_distribution(n):
    for labels in partition_states(n):
        assert np.allclose(q_marginals(labels), q_from_patterns(output_distribution(qft(n), labels), n))


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_theorem_III_1(n):
    """Theorem III.1 against the simulation, for every partition state of n photons."""
    for labels in partition_states(n):
        assert np.allclose(q_marginals_theorem(labels), q_marginals(labels), atol=1e-12)


def test_shift_invariance():
    """Eq. A30: after the QFT, an output and the same output moved by k modes are equally likely."""
    for occupation in ((1, 1, 1, 1), (1, 1, 0, 0), (2, 1, 0, 0), (1, 0, 1, 1, 0)):
        p = fock_distribution(qft(len(occupation)), occupation)
        assert all(np.isclose(p[s], p[s[k:] + s[:k]]) for s in p for k in range(len(s)))


def test_mixture():
    weights = {(0, 0, 0): 0.7, (0, 0, 1): 0.2, (0, 1, 2): 0.1}
    assert np.allclose(mixture(weights, q_marginals), [0.7 + 0.3 / 3, 0.3 / 3, 0.3 / 3])


# --------------------------------------------------------------------------- wrong input


def test_wrong_input():
    with pytest.raises(ValueError, match="4 photons do not fit in 3 input modes"):
        output_distribution(qft(3), (0, 0, 0, 1))
    with pytest.raises(ValueError, match="not unitary"):
        output_distribution(2 * qft(3), (0, 0, 0))
    with pytest.raises(ValueError):
        fock_distribution(qft(3), (1, 1))  # one number per mode is needed
    with pytest.raises(ValueError):
        mixture({(0, 0): 0.5, (0, 0, 0): 0.5}, q_marginals)  # different numbers of photons
