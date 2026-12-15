from itertools import combinations

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import networkx as nx
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy.stats import t as student_t

from config import (COLUMN_WIDTH, MUTATION, NATURAL_EARTH_URL, RECOMBINATION, SEED, TARGET, TEXT_WIDTH,
                    TOPOLOGY_LABELS)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.linewidth": 0.6,
})

CURVE_COLORS = ["#000000", "#008cff", "#e60202"]
STATE_COLORS = ["#98CC38", "#000000", "#008cff", "#e60202"]


def save_figure(fig, path):
    plt.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def place_tree_node(graph, node, parent, depth, positions, leaves):
    children = []
    for neighbor in graph[node]:
        if neighbor != parent:
            children.append(neighbor)
    if children:
        child_x = []
        for child in children:
            child_x.append(place_tree_node(graph, child, node, depth + 1, positions, leaves))
        x = (child_x[0] + child_x[-1]) / 2
    else:
        x = leaves["next"]
        leaves["next"] += 1
    positions[node] = (x, -depth)
    return x


def tree_positions(graph):
    positions = {}
    leaves = {"next": 0}
    place_tree_node(graph, 0, None, 0, positions, leaves)
    width = max(leaves["next"] - 1, 1)
    deepest = 0
    for x, y in positions.values():
        deepest = max(deepest, -y)
    height = max(1, deepest)
    scaled = {}
    for node in positions:
        x, y = positions[node]
        scaled[node] = (x / width, y / height)
    return scaled


def hub_positions(graph):
    hub = None
    for node in graph:
        if hub is None or graph.degree[node] > graph.degree[hub]:
            hub = node
    shells = list(nx.bfs_layers(graph, [hub]))
    positions = nx.shell_layout(graph, nlist=shells)
    rng = np.random.default_rng(SEED)
    for shell in shells[1:]:
        for node in shell:
            positions[node] += rng.uniform(-0.025, 0.025, size=2)
    return positions


def plot_topologies(path):
    n = 25
    tree = nx.barabasi_albert_graph(n, m=1, seed=SEED)
    random_graph = nx.erdos_renyi_graph(n, p=0.2, seed=SEED)
    small_world = nx.watts_strogatz_graph(n, k=6, p=0.3, seed=SEED)
    scale_free = nx.barabasi_albert_graph(n, m=2, seed=SEED)
    panels = [
        ("Random Tree", tree, tree_positions(tree)),
        ("Erdős-Rényi", random_graph, nx.spring_layout(random_graph, seed=SEED)),
        ("Watts-Strogatz", small_world, nx.circular_layout(small_world)),
        ("Barabási-Albert", scale_free, hub_positions(scale_free)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_WIDTH, 2.1), layout="constrained")
    for ax, (title, graph, positions) in zip(axes, panels):
        ax.set_box_aspect(1)
        ax.set_aspect("equal", adjustable="datalim")
        nx.draw_networkx_edges(graph, positions, ax=ax, edge_color="#B0B7BE", width=0.6)
        nx.draw_networkx_nodes(graph, positions, ax=ax, node_color="#264653", node_size=18, linewidths=0)
        ax.margins(0.08)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_sird_states(states, time_horizon, path):
    num_nodes = states["S"].shape[1]
    fig, axes = plt.subplots(num_nodes, 1, sharex=True, figsize=(COLUMN_WIDTH, num_nodes * 1.2))
    if num_nodes == 1:
        axes = [axes]
    ymax = states["S"].max(axis=None) * 1.01
    for node in range(num_nodes):
        ax = axes[node]
        for key, color in zip(("S", "I", "R", "D"), STATE_COLORS):
            ax.plot(time_horizon, states[key][:, node], color=color, linestyle="-", marker="o", linewidth=1.0,
                    markersize=3, markevery=5, markeredgewidth=0)
        ax.set_xlim([0, 100])
        ax.set_ylim(0, ymax)
        ax.set_ylabel(f"Node {node + 1}", fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.yaxis.get_offset_text().set_fontsize(7)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if node < num_nodes - 1:
            ax.tick_params(labelbottom=False, bottom=False)
    axes[-1].set_xlabel("Time (days)", fontsize=9)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.15)
    fig.text(0.5, 1.0, " ", transform=fig.transFigure, fontsize=1, va="bottom", ha="center")
    save_figure(fig, path)


def mask_small_values(data):
    values = data.copy().astype(float)
    values[values <= 1] = np.nan
    return values


def plot_reconstruction_grid(ground, reported, inferred, population, max_day, path):
    rows = [(ground, "Ground Truth"), (reported, "Reported"), (inferred, "Inferred")]
    fig, axes = plt.subplots(3, 3, sharex=True, sharey=True, figsize=(COLUMN_WIDTH, 3 * 1.2))
    for row in range(3):
        data, row_label = rows[row]
        for column in range(3):
            ax = axes[row, column]
            for key, color in zip(("I", "R", "D"), CURVE_COLORS):
                y = mask_small_values(data[key][:, column]) / population[column]
                ax.plot(y, color=color, linestyle="-", linewidth=1.0, marker="o", markersize=3, markevery=5,
                        markeredgewidth=0)
                if not np.all(np.isnan(y)):
                    ax.axvline(int(np.nanargmax(y)), color=color, linestyle="--", linewidth=0.8)
            ax.set_yscale("log")
            ax.set_xlim([0, max_day - 1])
            ax.set_ylim([1e-6, 1e0])
            ax.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
            ax.set_xticks(range(0, int(max_day), 20))
            ax.grid(axis="y", linestyle="--", alpha=0.3)
            if row == 0:
                ax.set_title(f"Node {column + 1}", fontsize=7)
            if row < 2:
                ax.tick_params(labelbottom=False, bottom=False)
            if column == 0:
                ax.set_ylabel(row_label, fontsize=7)
                ax.tick_params(axis="y", labelsize=6)
                ax.tick_params(axis="x", labelsize=6)
            else:
                ax.tick_params(labelleft=False, left=False)
                ax.tick_params(axis="x", labelsize=6)
    axes[-1, 1].set_xlabel("Time (days)", fontsize=9)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.1, wspace=0.05)
    fig.text(0.5, 1.0, " ", transform=fig.transFigure, fontsize=1, va="bottom", ha="center")
    save_figure(fig, path)


def plot_country_curves(data, node, population, max_day, path):
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.4))
    for key, color in zip(("I", "R", "D"), CURVE_COLORS):
        y = mask_small_values(data[key][:, node]) / population
        ax.plot(y, color=color, linestyle="--", marker="o", linewidth=1.5, markersize=4)
        peak = 0.02
        if not np.all(np.isnan(y)):
            peak = int(np.nanargmax(y))
        ax.axvline(peak, color=color, linestyle="--", linewidth=1.0)
    ax.set_xlabel("Time (days)", fontsize=8)
    ax.set_xlim([0, max_day - 1])
    ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    save_figure(fig, path)


def metric_means(node_counts, scores, metric):
    means = {"recovered": [], "noisy": []}
    errors = {"recovered": [], "noisy": []}
    for num_nodes in node_counts:
        for kind in ("recovered", "noisy"):
            key = f"{metric}_{kind}_vs_truth"
            values = []
            for score in scores.get(num_nodes, []):
                if key in score:
                    values.append(score[key])
            if values:
                means[kind].append(np.mean(values))
                errors[kind].append(1.96 * (np.std(values) / np.sqrt(len(values))))
            else:
                means[kind].append(np.nan)
                errors[kind].append(0)
    return means, errors


def plot_metric_bars(node_counts, all_scores, topologies, metric, path):
    x = np.arange(len(node_counts))
    width = 0.25
    fig, axes = plt.subplots(len(topologies), 1, sharex=True, figsize=(COLUMN_WIDTH, len(topologies) * 1.2))
    for row in range(len(topologies)):
        ax = axes[row]
        topology = topologies[row]
        means, errors = metric_means(node_counts, all_scores.get(topology, {}), metric)
        ax.set_facecolor("#EAEAEA")
        ax.grid(axis="y", linestyle="-", color="white", zorder=0)
        ax.axhline(0, color="black", linewidth=0.8, zorder=1)
        ax.bar(x - width / 2, means["recovered"], width, yerr=errors["recovered"], capsize=3, color="#00BFC4",
               edgecolor="black", zorder=3)
        ax.bar(x + width / 2, means["noisy"], width, yerr=errors["noisy"], capsize=3, color="#F8766D",
               edgecolor="black", zorder=3)
        ax.set_ylabel(TOPOLOGY_LABELS[topology], fontsize=7)
        ax.tick_params(axis="y", labelsize=6)
        recovered_bottom = np.array(means["recovered"]) - np.array(errors["recovered"])
        noisy_bottom = np.array(means["noisy"]) - np.array(errors["noisy"])
        lowest = np.nanmin(np.concatenate([[0], means["recovered"], means["noisy"], recovered_bottom, noisy_bottom]))
        ax.set_ylim(lowest - 0.1, 1.1)
        if row < len(topologies) - 1:
            ax.tick_params(labelbottom=False, bottom=False)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(node_counts, fontsize=6)
    axes[-1].set_xlabel("Number of Nodes", fontsize=9)
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.05)
    save_figure(fig, path)


def paired_values(rows, metric):
    values = []
    for row in rows:
        if metric == "OBJ" and row["brdd_status"] != "target reached":
            continue
        pair = []
        for method in ("brdd", "ma"):
            text = row[f"{method}_{metric}"]
            if text == "":
                pair.append(np.nan)
            else:
                pair.append(float(text))
        if np.isfinite(pair[0]) and np.isfinite(pair[1]):
            values.append(pair)
    return np.array(values).reshape(-1, 2)


def plot_comparison_bars(rows, metric, title, ylabel, path):
    values = paired_values(rows, metric)
    n = len(values)
    means = values.mean(axis=0)
    ci = None
    if n > 1:
        ci = student_t.ppf(0.975, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n)
    positions = [0, 0.6]
    fig, ax = plt.subplots(figsize=(2.65, 3.0), layout="constrained")
    bars = ax.bar(positions, means, width=0.30, color=["#176493", "#B45318"], yerr=ci, capsize=4,
                  error_kw={"elinewidth": 1})
    ax.set_xticks(positions, ["B-RDD", "Random Search"])
    ax.set(title=title, ylabel=ylabel, xlim=(-0.28, 0.88))
    if metric == "solve_s":
        ax.set_yscale("log")
        bottom, top = ax.get_ylim()
        bottom = min(1, bottom)
        ax.set_ylim(bottom, top * (top / bottom) ** 0.09)
        ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:g}"))
        labels = []
        for mean in means:
            labels.append(f"{mean:.1f} s")
        ax.bar_label(bars, labels=labels, padding=3, fontweight="bold")
    elif metric == "OBJ":
        ax.set_ylim(0.990, 1.000)
        ax.set_yticks(np.linspace(0.990, 1.000, 6))
        ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:.3f}"))
        ax.axhline(TARGET, color="0.35", linestyle="--", linewidth=1)
        ax.annotate(f"Target {TARGET:g}", xy=(0.5, TARGET), xycoords=ax.get_yaxis_transform(), xytext=(0, -3),
                    textcoords="offset points", ha="center", va="top", fontsize=7, color="0.35")
    else:
        ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    fig.savefig(path)
    plt.close(fig)


def plot_parameter_sweep(results, baseline, path):
    panels = [("F", "Mutation factor $F$", MUTATION), ("Cr", "Recombination $C_r$", RECOMBINATION)]
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH * 2, 2.4))
    for ax, (which, xlabel, default) in zip(axes, panels):
        values = sorted(results[which])
        nrmse_values = []
        for value in values:
            nrmse_values.append(results[which][value])
        ax.plot(values, nrmse_values, marker="o", markersize=4, color="#00BFC4", linewidth=1.3, zorder=3,
                label="Reconstruction")
        ax.axhline(baseline, color="#F8766D", linestyle="--", linewidth=1, zorder=2, label="No correction")
        ax.axvline(default, color="gray", linestyle=":", linewidth=1, zorder=1)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Normalized RMSE vs. truth", fontsize=8)
    axes[-1].legend(fontsize=6, frameon=False, loc="best")
    plt.tight_layout()
    save_figure(fig, path)


def plot_scaling(node_counts, minutes, path):
    slope = minutes[0] / node_counts[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([0, node_counts[-1]], [0, slope * node_counts[-1]], "--", color="gray",
            label=f"Ideal O(N) (anchored at N={node_counts[0]})")
    ax.plot(node_counts, minutes, "o-", color="red", label="Measured runtime")
    ax.set_xlabel("Number of nodes N")
    ax.set_ylabel("Reconstruction time (min)")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def load_world():
    if "naturalearth_lowres" in gpd.datasets.available:
        world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    else:
        world = gpd.read_file(NATURAL_EARTH_URL).rename(columns={"ADMIN": "name"})
    return world[["name", "geometry"]]


def main_part(geometry, point):
    if geometry.geom_type != "MultiPolygon":
        return geometry
    for part in geometry.geoms:
        if part.contains(point):
            return part
    return geometry.geoms[0]


def plot_country_map(world, populations, map_names, trim, path):
    x_left, x_right, y_top, y_bottom = trim
    names = {}
    for country in populations:
        names[country] = map_names.get(country, country)
    subset = world[world["name"].isin(names.values())].copy()
    centroids = {}
    bounds = []
    for country in names:
        rows = subset[subset["name"] == names[country]]
        if rows.empty:
            print(f"Could not find {country} on the world map.")
            continue
        geometry = rows.geometry.iloc[0]
        point = geometry.representative_point()
        centroids[country] = (point.x, point.y)
        bounds.append(main_part(geometry, point).bounds)
    colormap = plt.cm.tab10
    if len(centroids) > 10:
        colormap = plt.cm.tab20
    colors = {}
    index = 0
    for country in centroids:
        colors[country] = colormap(index % colormap.N)
        index += 1
    min_x = min(bound[0] for bound in bounds)
    min_y = min(bound[1] for bound in bounds)
    max_x = max(bound[2] for bound in bounds)
    max_y = max(bound[3] for bound in bounds)
    span_x = max_x - min_x
    span_y = max_y - min_y
    lon_min = min_x + x_left * span_x
    lon_max = max_x - x_right * span_x
    lat_min = min_y + y_bottom * span_y
    lat_max = max_y - y_top * span_y
    width = 9.0
    fig, ax = plt.subplots(figsize=(width, width * (lat_max - lat_min) / (lon_max - lon_min)))
    world.plot(ax=ax, color="#f2f2f2", edgecolor="#bbbbbb", linewidth=0.4, zorder=1)
    for country in centroids:
        subset[subset["name"] == names[country]].plot(ax=ax, color=colors[country], edgecolor="#333333",
                                                      linewidth=0.6, zorder=2)
    for first, second in combinations(centroids.keys(), 2):
        ax.add_patch(FancyArrowPatch(centroids[first], centroids[second], connectionstyle="arc3,rad=0.12",
                                     arrowstyle="-", linewidth=0.9, color="#1a1a1a", alpha=0.25, zorder=3))
    offsets = [(0, 8), (0, -13), (11, 3), (-11, 3)]
    font_size = max(6.0, 9.0 - 0.15 * len(centroids))
    largest = max(populations[country] for country in centroids)
    index = 0
    for country in centroids:
        x, y = centroids[country]
        ax.scatter(x, y, s=40 + 160 * populations[country] / largest, color=colors[country], edgecolor="black",
                   linewidth=0.6, zorder=4)
        dx, dy = offsets[index % len(offsets)]
        alignment = "center"
        if dx > 0:
            alignment = "left"
        if dx < 0:
            alignment = "right"
        ax.annotate(country, (x, y), textcoords="offset points", xytext=(dx, dy), ha=alignment, va="center",
                    fontsize=font_size, fontweight="bold", zorder=5,
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.75})
        index += 1
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    save_figure(fig, path)
