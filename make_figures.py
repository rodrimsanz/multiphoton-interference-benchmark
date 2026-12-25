"""Draw the figures of the README: python make_figures.py"""

from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Wedge

from cyclic import compare, estimate_cyclic, sample_cyclic, simulate_cyclic
from photons import (output_distribution, output_patterns, partition_states, period, q_marginals_theorem,
                     q_value, qft)
from protocol import (bound_divisors, divisors, example_state, hoeffding, period_weights, pseudo_inverse,
                      runs_needed_cyclic, runs_needed_qft, sample_q, simulate_qft)
from style import CORAL, GREY, INK, MINT, MUSTARD, ROSE, SKY, SLATE, TEAL, dots, use_style
from theorems import marginals_by_period, optimality, success_probability

FOLDER = Path(__file__).parent / "figures"
PHOTONS = (TEAL, CORAL, MUSTARD, SLATE)  # colour of each group of identical photons


def photon(ax, x, y, color, radius=0.17):
    ax.add_patch(Circle((x, y), radius, fc=color, ec=INK, lw=1.4, zorder=5))
    shine = (x - 0.3 * radius, y + 0.35 * radius)
    ax.add_patch(Circle(shine, 0.22 * radius, fc="white", ec="none", zorder=6))


def fraction(p):
    return str(Fraction(p).limit_denominator(100))


def protocol():
    """The idea in one picture, for three photons."""
    fig = plt.figure(figsize=(13, 5.2), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 13), ylim=(0, 5.2), aspect="equal")
    ax.axis("off")
    headers = ((1.15, "1. One photon\nper input"), (4.05, "2. Fourier\ninterferometer"),
               (6.75, "3. Count photons\nin each output"), (9.0, "4. Add the numbers\nof the outputs"),
               (11.7, "5. Repeat, and see\nhow often each Q appears"))
    for x, text in headers:
        for line, height in zip(text.split("\n"), (4.92, 4.69)):
            ax.text(x, height, line, ha="center", va="baseline", fontsize=12.5, weight="bold")
    rows = ((3.4, (0, 0, 0), (1, 1, 1), "identical photons"),
            (1.05, (0, 0, 1), (2, 0, 1), "one is different"))
    for y0, labels, clicks, title in rows:
        ys = y0 + 0.62 * np.array([1, 0, -1])
        ax.text(1.15, y0 - 1.02, title, ha="center", va="center", fontsize=12, color=GREY)
        ax.add_patch(FancyBboxPatch((3.05, y0 - 0.95), 2, 1.9, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=SKY, ec=INK, lw=1.6, zorder=2))
        t = np.linspace(0, 1, 60)
        for a in ys:
            for b in ys:
                path = a + (b - a) * (3 * t**2 - 2 * t**3)
                ax.plot(3.05 + 2 * t, path, color=SLATE, lw=1.3, alpha=0.65, zorder=3)
        for j, (y, label, count) in enumerate(zip(ys, labels, clicks), 1):
            ax.plot([1.15, 3.05], [y, y], color=INK, lw=1.5, zorder=1)
            ax.plot([5.05, 6.55], [y, y], color=INK, lw=1.5, zorder=1)
            photon(ax, 1.15, y, PHOTONS[label])
            face = MINT if count else "white"
            ax.add_patch(Wedge((6.55, y), 0.24, -90, 90, fc=face, ec=INK, lw=1.4, zorder=4))
            ax.text(5.8, y + 0.13, f"output {j}", ha="center", fontsize=11.5, color=GREY)
            ax.text(7.0, y, str(count), ha="center", va="center", fontsize=13)
        modes = np.repeat([1, 2, 3], clicks)
        middle = dict(ha="center", va="center", fontsize=14)
        ax.text(9.0, y0 + 0.2, " + ".join(map(str, modes)) + f" = {modes.sum()}", **middle)
        ax.text(9.0, y0 - 0.25, f"Q = {modes.sum()} mod 3 = {q_value(clicks)}", weight="bold", **middle)
        for k, p in enumerate(q_marginals_theorem(labels)):
            x = 10.75 + 0.7 * k
            ax.add_patch(Rectangle((x, y0 - 0.7), 0.5, 1.45 * p, fc=CORAL if k else TEAL, ec=INK, lw=1.4))
            ax.text(x + 0.25, y0 - 0.86, f"Q={k}", ha="center", va="center", fontsize=12)
            ax.text(x + 0.25, y0 - 0.57 + 1.45 * p, fraction(p), ha="center", va="center", fontsize=12)
        ax.plot([10.6, 12.8], [y0 - 0.7, y0 - 0.7], color=INK, lw=1.4)
    return fig


def output_probabilities():
    """Every output of the three-photon interferometer, for three input states."""
    patterns = sorted(output_patterns(3, 3), key=lambda s: (q_value(s), max(s) == 3, s[::-1]))
    states = (((0, 0, 0), TEAL, "identical"), ((0, 0, 1), CORAL, "one is different"),
              ((0, 1, 2), MUSTARD, "all different"))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(patterns))
    q = np.array([q_value(s) for s in patterns])
    first = np.flatnonzero(q)[0]
    ax.axvspan(first - 0.5, len(x) - 0.5, color=ROSE, alpha=0.55, lw=0)
    for i, (labels, color, name) in enumerate(states):
        distribution = output_distribution(qft(3), labels)
        p = np.array([distribution[s] for s in patterns])
        ax.bar(x + 0.27 * (i - 1), p, 0.27, color=color, ec=INK, lw=1.1,
               label=f"{name}: P(Q ≠ 0) = {fraction(p[q != 0].sum())}")
    ax.text(first - 0.6, 0.352, "allowed (Q = 0)", fontsize=11, ha="right")
    ax.text(first - 0.4, 0.352, "never seen with identical photons (Q ≠ 0)", fontsize=11)
    ax.set(xlim=(-0.5, len(x) - 0.5), ylim=(0, 0.375), ylabel="probability",
           title="Three photons in a Fourier interferometer")
    ax.set_xticks([])
    for i, s in enumerate(patterns):  # the output drawn as photons in three boxes
        box = ax.inset_axes((i - 0.42, -0.085, 0.84, 0.075), transform=ax.transData)
        box.set(xlim=(0, 3), ylim=(0, 3))
        box.axis("off")
        for j, count in enumerate(s):
            box.plot([j + 0.08, j + 0.92], [0, 0], color=INK, lw=2, clip_on=False)
            for level in range(count):
                box.plot(j + 0.5, 0.55 + 0.9 * level, ls="", clip_on=False, **dots("white", ms=7))
    ax.text(4.5, -0.105, "photons found in outputs 1, 2 and 3", ha="center", va="center", fontsize=11)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.92), fontsize=10.5)
    return fig


def periods(n=6):
    """P(Q = k) only depends on the period of the pattern of identical photons (Eq. 14)."""
    states = partition_states(n)
    simulated = marginals_by_period(n)
    all_periods = [period(s) for s in states]
    examples = {1: (0,) * 6, 2: (0, 1) * 3, 3: (0, 0, 1) * 2, 6: (0, 0, 1, 2, 0, 1)}
    fig, axes = plt.subplots(2, 4, figsize=(12, 5), height_ratios=(1, 1.15), sharey="row")
    for (ring, ax), (t, labels) in zip(axes.T, examples.items()):
        angle = np.pi / 2 - 2 * np.pi * np.arange(n) / n
        ring.add_patch(Circle((0, 0), 1, fill=False, ec=GREY, lw=1.2))
        for i, (a, label) in enumerate(zip(angle, labels), 1):
            photon(ring, np.cos(a), np.sin(a), PHOTONS[label], 0.24)
            ring.text(1.5 * np.cos(a), 1.5 * np.sin(a), i, ha="center", va="center", fontsize=11, color=GREY)
        ring.set(xlim=(-1.8, 1.8), ylim=(-1.7, 1.7), aspect="equal", title=f"period {t}")
        ring.axis("off")
        count = all_periods.count(t)
        ring.text(0, 0, f"{count} state{'s' * (count > 1)}", ha="center", va="center", fontsize=10)
        ax.bar(range(n), q_marginals_theorem(labels), 0.7, color=[TEAL] + [CORAL] * (n - 1), ec=INK, lw=1.1,
               label="theorem")
        ax.plot(range(n), simulated[t], ls="", label="exact simulation",
                **dots("white", clip_on=False, zorder=4))
        ax.set(xticks=range(n), ylim=(0, 1.1), xlabel="Q")
    axes[1, 0].set_ylabel("probability")
    axes[1, 0].legend(loc="upper right", fontsize=10.5)
    return fig


def optimal(n=3, searches=10):
    """No interferometer separates identical photons from one different photon better than the Fourier one."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    axes[0].plot(optimality(n, searches, seed=1).T, color=SLATE, lw=1.4, alpha=0.8)
    axes[0].axhline(1 - 1 / n, color=INK, ls="--", lw=1.5)
    axes[0].text(400, 1 - 1 / n + 0.02, "limit, 1 − 1/3", ha="right", fontsize=11)
    axes[0].set(title=f"Ten searches for a better interferometer, {n} photons", xlabel="random changes tried",
                ylabel="success probability", ylim=(0, 1))
    sizes = range(2, 7)
    for m in sizes:
        start = optimality(m, 20, seed=m, steps=0)
        axes[1].plot([m] * 20, start, ls="", label="random interferometers" if m == 2 else None,
                     **dots(SLATE, ms=5))
    axes[1].plot(sizes, [1 - 1 / m for m in sizes], color=INK, ls="--", lw=1.5, label="limit, 1 − 1/n")
    axes[1].plot(sizes, [success_probability(qft(m)) for m in sizes], ls="", label="Fourier interferometer",
                 **dots(TEAL))
    axes[1].set(title="The Fourier interferometer reaches the limit", xlabel="number of photons n",
                xticks=sizes)
    axes[1].legend(loc="lower right", fontsize=10.5)
    return fig


def inversion(runs=10000):
    """Six photons: from the histogram of Q to the weight of every period (Eqs. 19-21)."""
    state = {(0,) * 6: 0.7, (0, 1) * 3: 0.08, (0, 0, 1) * 2: 0.1, (0, 0, 0, 0, 0, 1): 0.12}
    names = ("1: identical", "2", "3", "6")
    q = np.arange(6)
    seen = sample_q(state, runs, seed=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), width_ratios=(1.2, 1))
    bottom = np.zeros(6)
    for (labels, weight), color, name in zip(state.items(), PHOTONS, names):
        p = weight * q_marginals_theorem(labels)
        axes[0].bar(q, p, 0.7, bottom, color=color, ec=INK, lw=1.1, label=f"period {name}")
        bottom += p
    axes[0].plot(q, np.bincount(seen, minlength=6) / runs, ls="", label=f"{runs:,} runs", **dots("white"))
    axes[0].set(title="What is measured: how often each Q appears", xlabel="Q", ylabel="probability")
    axes[0].legend(fontsize=10.5)
    error = pseudo_inverse(6)[:, seen].std(axis=1) / np.sqrt(runs)
    x = np.arange(4)
    axes[1].bar(x, state.values(), 0.7, color=PHOTONS, ec=INK, lw=1.1, label="true weights")
    axes[1].errorbar(x, period_weights(seen, 6).values(), error, ls="", ecolor=INK, capsize=4, zorder=3,
                     label=f"from {runs:,} runs", **dots("white"))
    axes[1].set(title="What is calculated: the weight of each period", xlabel="period", ylabel="weight")
    axes[1].set_xticks(x, divisors(6))
    axes[1].text(0.45, 0.68, "this one is $c_1$", va="center", fontsize=11)
    return fig


def previous_method(n=4, c1=0.8, runs=20000):
    """The cyclic interferometer, drawn as a ring, and its interference fringe."""
    fig, (ring, ax) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=(1, 1.35))
    ring.set(xlim=(-2.9, 2.9), ylim=(-2.75, 2.75), aspect="equal",
             title="Cyclic interferometer for four photons")
    ring.axis("off")
    turn = 2 * np.pi / n

    def place(radius, angle):
        return radius * np.sin(angle), radius * np.cos(angle)

    for k in range(n):
        a = turn * k
        x, y = place(1.0, a)
        ring.plot([0.5 * x, x], [0.5 * y, y], color=INK, lw=1.5, zorder=1)
        photon(ring, 0.45 * x, 0.45 * y, TEAL, 0.17)
        for side in (-1, 1):
            u, v = place(1.75, a + side * turn / 2)
            ring.plot([x, u], [y, v], color=SLATE, lw=1.6, zorder=1)
            direction = a + side * (turn / 2 - 0.2)
            d = place(2.45, direction)
            ring.plot([u, d[0]], [v, d[1]], color=INK, lw=1.5, zorder=1)
            ring.add_patch(Wedge(d, 0.2, -np.degrees(direction), 180 - np.degrees(direction), fc=MINT, ec=INK,
                                 lw=1.3, zorder=4))
        for left, low in ((x, y), place(1.75, a + turn / 2)):
            ring.add_patch(Rectangle((left - 0.17, low - 0.17), 0.34, 0.34, fc=SKY, ec=INK, lw=1.4, zorder=3))
    u, v = place(1.75, turn / 2)
    ring.add_patch(Circle((u / 2, (1 + v) / 2), 0.17, fc=MUSTARD, ec=INK, lw=1.4, zorder=5))
    ring.text(u / 2, (1 + v) / 2 - 0.01, "φ", ha="center", va="center", fontsize=11, zorder=6)
    phases = np.linspace(0, 2 * np.pi, 21)
    counts = sample_cyclic(n, c1, phases, runs, seed=0)
    found, error = estimate_cyclic(counts, phases)
    total = counts.sum(axis=1)
    contrast = (counts[:, 0] - counts[:, 1]) / total
    fine = np.linspace(0, 2 * np.pi, 200)
    ax.axhline(0, color=GREY, lw=1)
    ax.plot(fine / np.pi, found * np.cos(fine), color=SLATE)
    ax.errorbar(phases / np.pi, contrast, np.sqrt((1 - contrast**2) / total), ls="", ecolor=INK, capsize=3,
                **dots(SLATE))
    ax.set(title=f"The height of the fringe is $c_1$: {found:.3f} ± {error:.3f} (true value {c1})",
           xlabel="phase φ, in units of π", ylabel="contrast of the useful outputs", ylim=(-1, 1.05))
    ax.annotate("", (1, 0), (1, -found), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4))
    ax.text(1.03, -found / 2, "$c_1$", fontsize=13)
    return fig


def is_prime(n):
    return len(divisors(int(n))) == 2


def estimates(c1=0.8, runs=10000):
    """Simulated experiments with the same number of runs for both methods."""
    n_values = np.arange(2, 11)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), width_ratios=(1.7, 1))
    for shift, color, name in ((-0.16, TEAL, "Fourier (prime n)"), (0.16, SLATE, "cyclic")):
        for n in n_values:
            if name != "cyclic" and not is_prime(n):
                continue
            if name != "cyclic":
                found = simulate_qft(example_state(n, c1), runs, 5000, seed=n)
            else:
                found = simulate_cyclic(n, c1, runs, 5000, seed=n)
            low, high = np.quantile(found, (0.025, 0.975))
            axes[0].plot([n + shift] * 2, [low, high], color=color, lw=9, alpha=0.45, solid_capstyle="round")
            axes[0].plot([n + shift] * 12, found[:12], ls="", label=name if n == 2 else None,
                         **dots(color, ms=5))
    axes[0].axhline(c1, color=INK, ls="--", lw=1.3)
    axes[0].set(title=f"Estimates of $c_1$, each one from {runs:,} runs", xlabel="number of photons n",
                ylabel="$c_1$", xticks=n_values)
    axes[0].legend(loc="lower left")
    axes[1].semilogy(n_values, np.ones(len(n_values)), label="Fourier: all", **dots(TEAL))
    axes[1].semilogy(n_values, 2.0 ** (1 - n_values), label="cyclic: one in $2^{n-1}$", **dots(SLATE))
    axes[1].set(title="Share of the runs that can be used", xlabel="number of photons n", xticks=n_values,
                ylim=(1e-3, 2))
    axes[1].legend(loc="lower left")
    return fig


def scaling(error=0.05):
    """Runs needed for an error of 0.05 with 99.5% confidence: simulations (dots) and guarantees (lines)."""
    simulated = np.arange(2, 13)
    needed = np.array([compare(int(n), error=error) for n in simulated])
    primes = np.array([is_prime(k) for k in simulated])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    n = np.arange(2, 24)
    fourier = np.array([runs_needed_qft(int(k), error) for k in n])
    axes[0].semilogy(n, [runs_needed_cyclic(int(k), error) for k in n], color=SLATE,
                     label="cyclic, guarantee: $4^n$")
    axes[0].semilogy(simulated, needed[:, 1], ls="", label="cyclic, simulated", **dots(SLATE))
    axes[0].semilogy(n, fourier, color=TEAL, label=r"Fourier, guarantee: $n^2/\varphi(n)^2$")
    axes[0].semilogy(simulated[primes], needed[primes, 0], ls="", label="Fourier, simulated (prime n)",
                     **dots(TEAL))
    axes[0].set(title="Runs needed to know $c_1$ within ±0.05", xlabel="number of photons n", ylabel="runs",
                xticks=range(2, 24, 3))
    axes[0].legend(loc="upper left", fontsize=10.5)
    prime = np.array([is_prime(k) for k in n])
    axes[1].semilogy(n, [bound_divisors(int(k)) * hoeffding(error) for k in n], color=GREY, ls=":",
                     label="bound with the number of divisors, $x(n)^2$")
    axes[1].semilogy(n, fourier, color=TEAL, label=r"guarantee, $n^2/\varphi(n)^2$")
    axes[1].semilogy(simulated[primes], needed[primes, 0], ls="", label="simulated (prime n)", **dots(TEAL))
    axes[1].set(title="The Fourier protocol alone", xlabel="number of photons n", xticks=range(2, 24, 3),
                ylim=(300, 3e5))
    axes[1].semilogy(n[prime], fourier[prime], ls="", label="guarantee, prime n", **dots(MUSTARD, ms=6))
    axes[1].legend(loc="upper left", fontsize=10.5)
    return fig


def main():
    use_style()
    FOLDER.mkdir(exist_ok=True)
    for figure in (protocol, output_probabilities, periods, optimal, inversion, previous_method, estimates,
                   scaling):
        figure().savefig(FOLDER / f"{figure.__name__}.png")
        print(f"figures/{figure.__name__}.png")
        plt.close("all")


if __name__ == "__main__":
    main()
