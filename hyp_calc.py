
from pathlib import Path
import random

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.optimize import bisect
from scipy.special import expit, roots_legendre


weight_seed = 1105
sweep_seed = 2406

dt, tau, tau_depr = 0.01, 0.005, 0.5  # seconds
g_e, g_i, g_stim = 3.0, 4.5, 9.0
P0, f = 1.0, 0.8
rf_positions, rf_stim_width, rf_dwell = 1000, 0.8, 0.06
rf_threshold = 7.0  # Hz

root = Path(globals().get("__file__", "reproduce.py")).resolve().parent
output = root
tau_angle = 2 * np.pi
plt.style.use("default")


# %% Hyperbolic graph generator
def generate_network(N, K, T, gamma, seed):
    curve = 1.0
    if N < 2 or not 0 < K < N - 1:
        raise ValueError("Use N >= 2 and 0 < K < N - 1.")
    if not np.isfinite(gamma) or gamma < 2 or not np.isfinite(T) or T <= 0:
        raise ValueError("Use finite gamma >= 2 and finite T > 0.")

    alpha = (gamma - 1) * curve / 2
    if T > 1:
        alpha /= T

    def connection_probability(r1, r2, t1, t2, R):
        cosh_distance = np.cosh(curve * (r1 - r2)) + (
            2 * np.sinh(curve * r1) * np.sinh(curve * r2) * np.sin((t1 - t2) / 2)**2
        )
        return expit((curve * R - np.arccosh(cosh_distance)) / (2 * T))

    # Find R from the expected degree over two radii and their angular separation.
    x, w = roots_legendre(96)
    u, w = (x + 1) / 2, w / 2
    delta = np.pi * u**2
    angular_weights = 2 * u * w

    def r_func(R):
        r = R * u
        density = (
            alpha * np.exp(alpha * (r - R)) * (-np.expm1(-2 * alpha * r))
            / np.expm1(-alpha * R)**2
        )
        wr = R * w * density
        p = connection_probability(r[:, None, None], r[None, :, None], delta, 0, R)
        mean_p = np.sum(p * wr[:, None, None] * wr[None, :, None] * angular_weights)
        return K - (N - 1) * mean_p

    R = bisect(r_func, 1.0, 50.0, xtol=1e-5)
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, tau_angle, N)
    radius = np.arccosh(1 + (np.cosh(alpha * R) - 1) * rng.random(N)) / alpha
    i, j = np.triu_indices(N, 1)
    keep = rng.random(i.size) < connection_probability(
        radius[i], radius[j], theta[i], theta[j], R
    )
    G = nx.Graph()
    G.add_nodes_from(range(N))
    G.add_edges_from(zip(i[keep], j[keep]))
    return G, theta, radius, R


# %% Rate model
def angle_difference(x, center, period=tau_angle):
    return (x - center + period / 2) % period - period / 2


def cosine_drive(theta, center, width, peak, power=1):
    x = np.abs(angle_difference(theta, center))
    lobe = 0.5 * (1 + np.cos(tau_angle * x / width))
    return peak * np.where(x <= width / 2, lobe**power, 0.0)


def simulate(weights, drives, steps, step_dt=dt, trace=False):
    # Integrate current and synaptic release, holding each stimulus fixed.
    n = len(weights)
    current = np.zeros(n)
    release = np.zeros(n)
    rates = np.empty((len(drives) * steps if trace else len(drives), n))
    for i, drive in enumerate(drives):
        for j in range(steps):
            rate = np.clip(current, 0, 100.1)
            release = (tau_depr * release + step_dt * P0) / (
                tau_depr + step_dt * (1 + tau_depr * rate * (1 - f))
            )
            recurrent = (weights @ (release * rate)) / n
            current = (tau * current + step_dt * (drive + recurrent)) / (tau + step_dt)
            if trace:
                rates[i * steps + j] = rate
        if not trace:
            rates[i] = rate
    return rates


def receptive_fields(theta, weights):
    # Sweep the stimulus and keep the widest group of active positions.
    positions = np.linspace(0, tau_angle, rf_positions).round(3).tolist()
    random.Random(sweep_seed).shuffle(positions)
    positions = np.asarray(positions[:-1])
    distance = angle_difference(theta[None, :], positions[:, None], theta.max())
    drives = g_stim * np.exp(-np.abs(distance) / rf_stim_width)
    response = simulate(weights, drives, round(rf_dwell / dt))

    sizes = np.zeros(len(theta))
    centers = (theta + 0.8 * tau_angle) % tau_angle
    for i, active in enumerate(response.T >= rf_threshold):
        angles = np.sort(positions[active])
        if angles.size < 2:
            continue
        gaps = np.flatnonzero(np.diff(angles) >= 0.06) + 1
        size = max(group[-1] - group[0] for group in np.split(angles, gaps))
        if size >= 0.02:
            sizes[i] = size
    return sizes, centers


# %% Plotting
def panel(ax, letter):
    ax.set_title(letter, loc="left", fontweight="bold", fontsize=13, pad=6)


def disk(ax, positions, edges, rates=None):
    ax.add_collection(LineCollection(
        positions[edges], colors="#333333", linewidths=0.28, alpha=0.16, zorder=1
    ))
    if rates is None:
        points = ax.scatter(*positions.T, s=6, color="#131171", linewidths=0, zorder=2)
    else:
        points = ax.scatter(*positions.T, s=13, c=rates, cmap="plasma",
                            edgecolors="black", linewidths=0.12, vmin=0, zorder=2)
    ax.set(xlim=(-1.04, 1.04), ylim=(-1.04, 1.04), aspect="equal")
    ax.axis("off")
    return points


def plot_network(positions, edges, degree):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.8, 4.0), layout="constrained")
    disk(ax_a, positions, edges)
    bins = np.geomspace(0.8, max(1.5, degree.max() + 0.5), 23)
    counts, _ = np.histogram(degree[degree > 0], bins=bins)
    k = np.sqrt(bins[:-1] * bins[1:])
    density = counts / np.diff(bins)
    occupied = counts > 0
    ax_b.loglog(k[occupied], density[occupied], "ko", markersize=4)
    ax_b.set(xlabel="Node degree", ylabel="Frequency density")
    panel(ax_a, "a")
    panel(ax_b, "b")
    return fig


def plot_rate_dynamics(theta, positions, edges, weights, center):
    fig = plt.figure(figsize=(9.8, 7.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.8, 1))
    ax_c = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, :])

    wide_peak, narrow_peak = 25, 50 / 3
    shifted = (theta + np.pi - center) % tau_angle
    grid = np.linspace(0, tau_angle, 401)
    for peak, power, color in [(wide_peak, 1, "#d1495b"), (narrow_peak, 3, "#2878b5")]:
        drive = cosine_drive(theta, center, tau_angle, peak, power)
        rates = simulate(weights, [drive], round(1 / dt))[0]
        stimulus = cosine_drive(grid, np.pi, tau_angle, peak, power)
        ax_c.plot(grid, stimulus, "--", color=color, linewidth=1.5)
        ax_c.scatter(shifted, rates, color=color, s=9, alpha=0.48, linewidths=0)
    style = ax_c.legend(handles=[
        Line2D([], [], color="#333333", linestyle="--", label="Stimulus"),
        Line2D([], [], color="#333333", marker="o", linestyle="none", label="Response"),
    ], loc="upper left", fontsize=9)
    ax_c.add_artist(style)
    ax_c.legend(handles=[
        Line2D([], [], color="#d1495b", label=r"$\pi$"),
        Line2D([], [], color="#2878b5", label=r"$0.6\pi$"),
    ], title="Stimulus width (FWHM)", loc="upper right", fontsize=9, title_fontsize=9)
    ax_c.set(xlim=(0, tau_angle), xlabel=r"$dH$ coordinate, rad", ylabel="Firing rate, Hz")

    drive = cosine_drive(theta, center - tau_angle / 9, tau_angle, narrow_peak, 3)
    rates = simulate(weights, [drive], round(1 / dt))[0]
    points = disk(ax_e, positions, edges, rates)
    fig.colorbar(points, ax=ax_e, orientation="horizontal", shrink=0.70,
                 pad=0.02, fraction=0.06, label="Firing rate, Hz")

    centers = (np.pi, 5 * np.pi / 3, np.pi / 2)
    widths = (tau_angle, np.pi / 2, np.pi)
    drives = [cosine_drive(theta, c, w, narrow_peak, 3) for c, w in zip(centers, widths)]
    dt_dynamic = dt / 10
    trace = simulate(weights, drives, round(0.5 / dt_dynamic), dt_dynamic, trace=True)
    time = np.arange(len(trace)) * dt_dynamic * 1000
    order = np.argsort(theta)
    heatmap = ax_d.pcolormesh(time, theta[order], trace[:, order].T,
                             cmap="viridis", shading="auto", vmin=0)
    ax_d.set(xlim=(0, len(trace) * dt_dynamic * 1000), ylim=(0, tau_angle),
             xlabel="Time, ms", ylabel=r"$dH$ coordinate, rad")
    ax_d.set_yticks(np.linspace(0, tau_angle, 5),
                    ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax_max = ax_d.twinx()
    ax_max.plot(time, trace.max(axis=1), color="red", linewidth=0.85)
    ax_max.set_ylabel("Maximal firing rate, Hz", color="red")
    ax_max.tick_params(axis="y", colors="red")
    cbar = fig.colorbar(heatmap, cax=ax_d.inset_axes([0.39, 0.23, 0.24, 0.045]),
                        orientation="horizontal")
    cbar.set_label("Firing rate, Hz", color="white", labelpad=0)
    cbar.ax.tick_params(colors="white", labelsize=9, pad=1)
    cbar.outline.set_edgecolor("white")

    for ax, letter in zip((ax_c, ax_d, ax_e), "cde"):
        panel(ax, letter)
    return fig


def plot_receptive_fields(sizes, centers, radius, degree):
    fig, ((ax_a, ax_b), (ax_d, ax_e)) = plt.subplots(
        2, 2, figsize=(9.4, 7.1), layout="constrained"
    )
    present = sizes > 0
    values = sizes[present]
    log_size = np.log(values)

    for c, size in zip(centers[present], values):
        left = (c - size / 2) % tau_angle
        right = left + size
        ax_a.hlines(size, left, min(right, tau_angle), color="#ff3030", lw=1.15, alpha=0.88)
        if right > tau_angle:
            ax_a.hlines(size, 0, right - tau_angle, color="#ff3030", lw=1.15, alpha=0.88)
    low = max(0, values.min() - 0.012 * np.ptp(values)) if values.size else 0
    ax_a.set(xlim=(0, tau_angle), ylim=(low, max(1, 1.05 * sizes.max())),
             xlabel=r"$dH$ coordinate, rad", ylabel="Receptive field size, rad")
    ax_a.set_xticks([0, np.pi, tau_angle], ["0", r"$\pi$", r"$2\pi$"])

    ax_b.set(xlabel="Receptive field size, rad", ylabel="Receptive fields, n")
    if values.size:
        bins = np.linspace(0.02, max(0.021, values.max()), 26)
        counts, _, _ = ax_b.hist(values, bins=bins, color="#2525b8", rwidth=0.90,
                                 edgecolor="white", linewidth=0.45)
        ax_b.set_xlim(bins[0], bins[-1])
        inset = ax_b.inset_axes([0.53, 0.49, 0.43, 0.47])
        midpoints = (bins[1:] + bins[:-1]) / 2
        density = counts / (counts.sum() * np.diff(bins))
        keep = counts > 0
        inset.loglog(midpoints[keep], density[keep], "o", color="#2525b8", markersize=3.6)
        inset.set(xlabel="RF size, rad", ylabel="Prob. density")
        inset.tick_params(labelsize=8)

    ax_d.scatter(radius[present], log_size, color="#303030", s=18, alpha=0.79)
    ax_d.set(xlabel=r"Hyperbolic radius $r$", ylabel=r"$\log S$")

    positive_k = present & (degree > 0)
    points = ax_e.scatter(degree[positive_k], np.log(sizes[positive_k]),
                          c=radius[positive_k], cmap="magma_r", s=20, alpha=0.75)
    ax_e.set(xscale="log", xlabel="Neuron degree", ylabel=r"$\log S$")
    ax_e.grid(which="both", alpha=0.20)
    if positive_k.any():
        cbar = fig.colorbar(points, cax=ax_e.inset_axes([0.14, 0.90, 0.38, 0.04]),
                            orientation="horizontal")
        cbar.set_label(r"Hyperbolic radius $r$", labelpad=0)
        cbar.ax.tick_params(labelsize=9, pad=1)
    for ax, letter in zip((ax_a, ax_b, ax_d, ax_e), "abde"):
        panel(ax, letter)
    return fig


# %% Run
def make_figures(G, theta, radius, R, center, folder):
    adjacency = nx.to_numpy_array(G, nodelist=range(len(G)), dtype=bool)
    degree = adjacency.sum(axis=1)
    edges = np.column_stack(np.nonzero(np.triu(adjacency, 1)))
    positions = (radius / R)[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))

    inhibition = -g_i * np.random.default_rng(weight_seed).random(adjacency.shape)
    weights = np.where(adjacency, g_e, np.trunc(inhibition))
    sizes, centers = receptive_fields(theta, weights)
    print(f"N = {len(G)}, edges = {len(edges)}, mean degree = {degree.mean():.3f}, R = {R:.5f}")
    print(f"Receptive fields: {np.count_nonzero(sizes)}/{len(G)} at {rf_threshold:g} Hz")

    figures = (
        plot_network(positions, edges, degree),
        plot_rate_dynamics(theta, positions, edges, weights, center),
        plot_receptive_fields(sizes, centers, radius, degree),
    )
    folder.mkdir(exist_ok=True)
    names = ("01_network.png", "02_rate_dynamics.png", "03_receptive_fields.png")
    for fig, name in zip(figures, names):
        fig.savefig(folder / name, dpi=170, facecolor="white")
    print(f"Figures saved to {folder}")


def main():
    G = nx.read_graphml(root / "network_hyp.graphml", node_type=int)
    theta = np.array([G.nodes[i]["angle"] for i in range(len(G))])
    radius = np.array([G.nodes[i]["radius"] for i in range(len(G))])
    R = 13.590194702148438
    make_figures(G, theta, radius, R, theta[169], output)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
