import csv

from config import (A1_NODE_COUNTS, A1_RESULTS, A1_SINGLE_NODES, A1_SINGLE_TOPOLOGY, A2_RESULTS, A4_RESULTS,
                    A5_RESULTS, A6_RESULTS, AMERICA_MAP_TRIM, AMERICA_POPULATIONS, EUROPE_MAP_TRIM,
                    EUROPE_POPULATIONS, FIGURE_COUNTRIES, FIGURES, RANKING_FIGURE_METRICS, TOPOLOGIES)
from data_io import load_npz, load_scores, make_dir
from delay import active_reports
from plotting import (load_world, plot_comparison_bars, plot_country_curves, plot_country_map, plot_metric_bars,
                      plot_parameter_sweep, plot_reconstruction_grid, plot_scaling, plot_sird_states, plot_topologies)


def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def make_single_example_figures():
    address = A1_RESULTS / f"single_{A1_SINGLE_TOPOLOGY}_n{A1_SINGLE_NODES}"
    parameters = load_npz(address / "parameters.npz")
    states = load_npz(address / "ground_truth.npz")
    ground = load_npz(address / "ground_truth_daily.npz")
    reported = load_npz(address / "reported.npz")
    inferred = load_npz(address / "inferred.npz")
    plot_sird_states(states, parameters["time_horizon"], FIGURES / "sim.pdf")
    plot_reconstruction_grid(ground, active_reports(reported), inferred, parameters["pop"],
                             parameters["time_horizon"][-1], FIGURES / "SIRDComplete.pdf")


def make_ranking_figures():
    all_scores = {}
    for topology in TOPOLOGIES:
        all_scores[topology] = {}
        for num_nodes in A1_NODE_COUNTS:
            all_scores[topology][num_nodes] = load_scores(A1_RESULTS / "ranking" / f"{topology}_n{num_nodes}.txt")
    for metric in RANKING_FIGURE_METRICS:
        plot_metric_bars(A1_NODE_COUNTS, all_scores, TOPOLOGIES, metric, FIGURES / f"{metric}.pdf")


def make_country_figures():
    directory = A2_RESULTS / "europe"
    parameters = load_npz(directory / "parameters.npz")
    reported = active_reports(load_npz(directory / "real_daily.npz"))
    inferred = load_npz(directory / "inferred.npz")
    max_day = parameters["time_horizon"][-1]
    for name in FIGURE_COUNTRIES:
        node = list(parameters["country_names"]).index(name)
        population = parameters["pop"][node]
        plot_country_curves(reported, node, population, max_day, FIGURES / f"daily_{name}.pdf")
        plot_country_curves(inferred, node, population, max_day, FIGURES / f"inferred_{name}.pdf")


def make_map_figures():
    world = load_world()
    plot_country_map(world, EUROPE_POPULATIONS, {}, EUROPE_MAP_TRIM, FIGURES / "world_map_six_countries.pdf")
    plot_country_map(world, AMERICA_POPULATIONS, {"US": "United States of America"}, AMERICA_MAP_TRIM,
                     FIGURES / "world_map_america.pdf")


def make_comparison_figures():
    rows = read_csv_rows(A4_RESULTS / "comparison.csv")
    plot_comparison_bars(rows, "solve_s", "Average Runtime", "Mean time (s, log scale)",
                         FIGURES / "brdd_random_search_comparison_runtime.pdf")
    plot_comparison_bars(rows, "OBJ", "Average Objective Score Reached", "Mean best OBJ",
                         FIGURES / "brdd_random_search_comparison_objective.pdf")
    plot_comparison_bars(rows, "NRMSE", "Average Reconstruction Error", "Mean NRMSE",
                         FIGURES / "brdd_random_search_comparison_nrmse.pdf")


def make_solver_figure():
    results = {"F": {}, "Cr": {}}
    for row in read_csv_rows(A5_RESULTS / "solver" / "param_robustness.csv"):
        results[row["which"]][float(row["value"])] = float(row["nrmse"])
    baseline = read_csv_rows(A5_RESULTS / "solver" / "param_robustness_baseline.csv")[0]
    plot_parameter_sweep(results, float(baseline["nrmse"]), FIGURES / "param_robustness_nrmse.pdf")


def make_scaling_figure():
    node_counts = []
    minutes = []
    for row in read_csv_rows(A6_RESULTS / "scaling.csv"):
        node_counts.append(int(row["num_nodes"]))
        minutes.append(float(row["minutes"]))
    plot_scaling(node_counts, minutes, FIGURES / "scaling.pdf")


def main():
    make_dir(FIGURES)
    plot_topologies(FIGURES / "topologies.pdf")
    make_single_example_figures()
    make_ranking_figures()
    make_country_figures()
    make_map_figures()
    make_comparison_figures()
    make_solver_figure()
    make_scaling_figure()


if __name__ == "__main__":
    main()
