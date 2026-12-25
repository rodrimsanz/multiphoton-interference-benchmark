# Benchmarking multiphoton interference

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

How identical are $n$ photons? This repository explains and simulates the answer of our paper

> R. M. Sanz, E. Annoni, S. C. Wein, C. G. Almudever, S. Mansfield, E. Derbyshire and R. Mezher, *Exponential improvement in benchmarking multiphoton interference*, [arXiv:2601.10289v1](https://arxiv.org/abs/2601.10289v1) (2026). [PDF](paper/arXiv-2601.10289v1.pdf)

The code is an independent illustration of the theory, written for this repository. It is not the code of the experiment. The simulations check the theorems with a few photons, run the protocol on simulated data, and compare the number of runs that it needs with the previous method.

![The protocol with three photons](figures/protocol.png)

*The idea in one picture. Identical photons always give Q = 0. If one photon is different, the other values appear too.*

## The problem

Photonic quantum computers work because identical photons interfere. Real sources make photons that differ a little, for example in colour or in arrival time, and then part of the interference is lost. We need a number that says how good the photons are.

For two photons this number comes from the Hong-Ou-Mandel experiment (1987): two identical photons that meet at a balanced beam splitter always leave together. For $n$ photons, tests on pairs are not enough. The paper describes the light as a mixture

```math
\rho = c_1\,\rho_{\parallel} + \sum_k c_k\,\rho_k^{\perp}
```

where $\rho_{\parallel}$ is the state with all the photons identical. Every $\rho_k^{\perp}$ is a *partition state* (Annoni and Wein, 2025): the photons form two or more groups, identical inside a group and fully distinguishable between groups. The weight $c_1$ is the **genuine n-photon indistinguishability**, and the task is to measure it with as few runs as possible.

## The idea

Send one photon into each input of a Fourier interferometer with $n$ inputs and $n$ outputs, and count the photons in every output. Then add the numbers of the outputs where the photons were found:

```math
Q = (\text{sum of the output numbers of all the photons}) \bmod n
```

Interference forbids every output with $Q \neq 0$ when the photons are identical. This zero-transmission law was known (Tichy et al., 2010). The paper calculates what happens with any other partition state, and turns it into a measurement of $c_1$.

![All the outputs for three photons](figures/output_probabilities.png)

*Exact probabilities of the ten possible outputs. The six outputs with Q ≠ 0 never appear with identical photons. With one different photon, or with all three different, they add up to 2/3.*

## The theorems, and where they are checked

The *period* of a pattern and the *success probability* are explained below the table.

| Result in the paper | In plain words | Function | Simulated for |
|---|---|---|---|
| Zero-transmission laws (Eqs. 8 and 9, known before) | Identical photons in a pattern of period $t$ only give values of $Q$ that are multiples of $m/t$, with $m$ modes | `theorems.suppression` | up to 7 modes |
| Theorem III.1 | $P(Q=k)$ depends only on which shifts of the inputs move every photon to the place of an identical one | `photons.q_marginals_theorem` against `q_marginals` | all partition states, up to 7 photons |
| Theorem B.3 | For a pattern of period $t$, $P(Q=k)=1/t$ if $k$ is a multiple of $n/t$, and 0 if not | `theorems.marginals_by_period` | all partition states, up to 7 photons |
| Theorem B.2 | One group of identical photons and one or more photons that differ from all the rest: $P(Q\neq0)=1-1/n$, for any $n$ | `theorems.obb_probability` | up to 7 photons |
| Theorem B.4 | If $n$ is prime, every state except the identical one gives $P(Q\neq0)=1-1/n$ | `theorems.prime_probability` | 2, 3, 5 and 7 photons |
| Theorems III.2 and B.5 | No interferometer and no choice of outputs can measure $c_1$ for every state with a success probability above $1-1/n$ | `theorems.optimality` | searches with 2, 3 and 4 photons (an illustration, not a proof) |
| Theorem E.1 | Identical photons in a pattern of period $t$, also when the numbers of photons and modes are different: the allowed values of $Q$ are equally likely (if $t$ and the number of photons per period share no factor) | `theorems.uniformity` | up to 6 modes |

The simulation adds up the exact probability of every output, from matrix permanents. The tests compare it with the formulas, with a slow textbook formula, and with the photonic simulator [Perceval](https://github.com/Quandela/Perceval).

**Only the period matters.** Put the photons on a ring, in the order of the inputs, and turn the ring until it looks the same for the first time. The number of steps is the period $t$. All the states with the same period give the same probabilities for $Q$.

![Period of the photon pattern and Q values for six photons](figures/periods.png)

*Six photons have 203 partition states and only four periods. Colours are groups of identical photons, and each ring shows one example.*

**The Fourier interferometer is optimal for prime n.** Theorem B.5 looks at the hardest case, identical photons against one different photon. The success probability is the probability of the chosen outputs with the different photon, minus the same with identical photons.

![Searches for a better interferometer](figures/optimal.png)

*Left: ten searches that start from random interferometers. Some stop at a lower value, none passes the limit. Right: the Fourier interferometer is exactly at the limit. The limit is a result of Stanisic and Turner (2018).*

## From Q to the indistinguishability

If $n$ is prime, one number is enough: the fraction of runs with $Q \neq 0$.

```math
c_1 = 1 - \frac{P(Q\neq0)}{1-1/n}
```

If $n$ is not prime there are more periods. For example, two groups that alternate (period 2) give $Q=0$ in half of the runs, and the formula above would count them as better photons than they are. The histogram of $Q$ is then a sum of one known shape per period, so a small linear system gives the weight of every period. The paper solves it with a pseudo-inverse in closed form (Eq. C9), and the weight of period 1 is $c_1$.

![From the histogram of Q to the weight of each period](figures/inversion.png)

*One simulated experiment with six photons. Bars are the true values and white dots come from 10,000 runs.*

## How many runs?

The previous method that measures $c_1$ is the **cyclic interferometer** of Pont et al. (2022). It has $2n$ modes, and $c_1$ is the height of an interference fringe. It only uses the runs with one photon in each pair of outputs, and these are one run in $2^{n-1}$.

![Cyclic interferometer and its fringe](figures/previous_method.png)

*Simulated with four photons and 20,000 runs for each of the 21 phases.*

The scaling results of the paper, for a fixed error on $c_1$:

| Method | Photons | Number of runs |
|---|---|---|
| cyclic interferometer | any $n$ | $O(4^n)$ |
| Fourier interferometer | $n$ prime | $O(1)$, optimal |
| Fourier interferometer | $n$ not prime | sub-polynomial in $n$ |

They come from two steps. Hoeffding's inequality says how many runs fix one probability: 1,198 runs for an error of 0.05 with 99.5% confidence. Then the statistical error grows on the way from the probabilities to $c_1$ (Appendix C). To cover this, the runs are multiplied by $n^2/\varphi(n)^2$ for the Fourier interferometer ($\varphi$ is Euler's totient function) and by $4^n$ for the cyclic one. For prime $n$ the first factor is $n^2/(n-1)^2$, which goes to 1.

![Number of runs of both methods](figures/scaling.png)

*Lines: guaranteed numbers of runs. Dots: runs that simulated experiments need for the same goal, an error of 0.05 with 99.5% confidence, on one example state with c1 = 0.8 (Fourier: prime n). Dotted line: a looser bound of the paper, with the number of divisors x(n) (Eq. C13).*

| Photons | Fourier, simulated | Fourier, guaranteed | Cyclic, simulated | Cyclic, guaranteed |
|---|---|---|---|---|
| 3 | 814 | 2,696 | 4,492 | 76,691 |
| 5 | 653 | 1,872 | 17,766 | 1.2 million |
| 7 | 613 | 1,631 | 70,786 | 20 million |
| 11 | 575 | 1,450 | 1.1 million | 5.0 billion |

How to read the figure and the table:

- The solid lines are guarantees. They hold for any mixture of partition states, so with both methods the simulated experiments need fewer runs than the lines.
- The simulated cost of the cyclic method doubles with each photon, because the share of useful runs halves. Its $4^n$ line is an upper bound for every state.
- The Fourier method is simulated for prime $n$, where the paper proves that the number of runs does not grow.
- In these simulated points the cyclic method uses only its best phase, φ = 0.

The same difference can be seen with a fixed number of runs:

![Estimates of both methods with 10,000 runs](figures/estimates.png)

*Left: 12 simulated experiments (dots) and the range that contains 95% of 5,000 of them (bands), for the same example state (Fourier: prime n). Right: share of the runs that each method can use, without photon loss.*

## The experiment

These numbers are **quoted from the paper** (Section IV) and are not produced by this code. Both methods ran on Ascella, a photonic processor of Quandela with 12 modes and a quantum-dot source.

| Photons | $c_1$, Fourier | $c_1$, cyclic |
|---|---|---|
| 3 | 0.815 ± 0.001 | 0.824 ± 0.007 |
| 4 | 0.695 ± 0.007 | 0.72 ± 0.01 |

With three photons the Fourier measurement took about 32 minutes and the cyclic one about 162 minutes. The paper explains the small differences between the methods with slow drifts of the processor, or an input state that is not exactly a mixture of partition states. It also warns that the two running times are hard to compare rigorously, because the detection and the data processing are different.

## Related work

- **F. H. B. Somhorst et al.**, *Quantum simulation of thermodynamics in an integrated quantum photonic processor*, [Nat. Commun. 14, 3895](https://doi.org/10.1038/s41467-023-38413-9) (2023). An earlier use of the same effect. It counts the outputs that identical photons never give, and from them it bounds how distinguishable the photons are. This is worked out for three photons.
- **L. Novo, M. Robbio, E. F. Galvão and N. J. Cerf**, *Native linear-optical protocol for efficient multivariate trace estimation*, [arXiv:2601.14204](https://arxiv.org/abs/2601.14204) (2026). Independent work, posted a few days after ours. Fourier interferometers estimate the trace of a product of several states of light, and the indistinguishability of photons is one application.
- **R. Schadow et al.**, *Certification of linear optical quantum state preparation*, [arXiv:2602.12269](https://arxiv.org/abs/2602.12269) (2026). Compares four ways to witness indistinguishability, the cyclic and the Fourier interferometer among them, in theory and with three photons.
- **M. Robbio, M. Oszmaniec, N. J. Cerf, E. Galvão and L. Novo**, *Optimal interferometric certification of multi-photon indistinguishability*, [arXiv:2609.37620](https://arxiv.org/abs/2609.37620) (2026). Works with another quantity, the fidelity to the closest state of identical photons, and does not assume a mixture of partition states.
- **V. Shchesnovich**, *Marginal bunching for in situ certification of multiparticle indistinguishability*, [arXiv:2610.25471](https://arxiv.org/abs/2610.25471) (2026). Bounds the indistinguishability from how often two particles are found in the same group of outputs. It uses the interferometer of the experiment itself, without a dedicated circuit.
- **S. N. van den Hoven, M. C. Anguita, S. Marzban and J. J. Renema**, *Quantum advantage for single-photon state characterization*, [arXiv:2512.04903](https://arxiv.org/abs/2512.04903) (2025). A different task: it measures the overlaps of all the pairs of photons.

## Limits

- **The input is assumed to be a mixture of partition states.** The paper explains that random permutations of the inputs can bring a general state to this form. The code does not simulate this step.
- **The photons are counted perfectly and none is lost.** The Fourier method needs detectors that count photons. The experiment used extra beam splitters and detectors that only see if there is light, and corrected the data. This is not simulated.
- **The theorems are checked for up to 7 photons.** The simulated experiments of the figures and the table draw $Q$ from the probabilities of Theorem III.1, for any number of photons, and the cyclic outputs from Eq. C5 of the paper, which the tests check for up to 4 photons.
- **The simulated numbers of runs depend on the example state.** It has $c_1=0.8$, and `protocol.example_state` shares the rest equally between one state for each other period and one state with a single different photon.

## Run it

```bash
pip install -r requirements.txt
jupyter lab                 # notebook.ipynb, the same story step by step
python make_figures.py      # redraw the figures

pip install -r requirements-dev.txt
pytest
```

```python
from protocol import estimate, example_state, sample_q, standard_error

state = example_state(6, c1=0.8)            # six photons, 80% of the time all identical
q_values = sample_q(state, runs=5000, seed=0)
print(f"c1 = {estimate(q_values, 6):.3f} +- {standard_error(q_values, 6):.3f}")   # c1 = 0.806 +- 0.007
```

| File | Content |
|---|---|
| `photons.py` | Partition states, interferometers, exact output probabilities, $Q$ values |
| `theorems.py` | One function per theorem |
| `protocol.py` | Simulated experiments, estimators of $c_1$, number of runs and bounds |
| `cyclic.py` | The cyclic interferometer and the comparison of both methods |
| `notebook.ipynb` | The whole story, one short step at a time |
| `make_figures.py`, `style.py` | Figures |
| `tests/` | Theorems, estimators and comparison with Perceval |

## How to cite

If this is useful for your work, please cite the paper:

```bibtex
@misc{sanz2026exponential,
  title         = {Exponential improvement in benchmarking multiphoton interference},
  author        = {Sanz, Rodrigo M. and Annoni, Emilio and Wein, Stephen C. and Almudever, Carmen G. and
                   Mansfield, Shane and Derbyshire, Ellen and Mezher, Rawad},
  year          = {2026},
  eprint        = {2601.10289},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph}
}
```

## References

- C. K. Hong, Z. Y. Ou and L. Mandel, *Measurement of subpicosecond time intervals between two photons by interference*, [Phys. Rev. Lett. 59, 2044](https://doi.org/10.1103/PhysRevLett.59.2044) (1987).
- M. C. Tichy, M. Tiersch, F. de Melo, F. Mintert and A. Buchleitner, *Zero-transmission law for multiport beam splitters*, [Phys. Rev. Lett. 104, 220405](https://doi.org/10.1103/PhysRevLett.104.220405) (2010).
- S. Stanisic and P. S. Turner, *Discriminating distinguishability*, [Phys. Rev. A 98, 043839](https://doi.org/10.1103/PhysRevA.98.043839) (2018).
- M. Pont et al., *Quantifying n-photon indistinguishability with a cyclic integrated interferometer*, [Phys. Rev. X 12, 031033](https://doi.org/10.1103/PhysRevX.12.031033) (2022).
- E. Annoni and S. C. Wein, *Incoherent behavior of partially distinguishable photons*, [arXiv:2502.05047](https://arxiv.org/abs/2502.05047) (2025).
- N. Heurtel et al., *Perceval: a software platform for discrete variable photonic quantum computing*, [Quantum 7, 931](https://doi.org/10.22331/q-2023-02-21-931) (2023).
- N. Maring et al., *A versatile single-photon-based quantum computing platform*, [Nature Photonics](https://doi.org/10.1038/s41566-024-01403-4) (2024), about the processor of the experiment.

## Licence

Code, notebook and figures: MIT, see [`LICENSE`](LICENSE). The paper in `paper/` is not covered: its authors keep the copyright, and arXiv distributes it under its own licence.
