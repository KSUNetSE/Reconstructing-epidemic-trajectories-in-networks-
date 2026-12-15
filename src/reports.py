import numpy as np


def format_millions(value):
    return f"{value / 1_000_000:.1f}M"


def format_ends(values, digits):
    return (f"[{values[0]:.{digits}f}, {values[1]:.{digits}f}, ..., {values[-3]:.{digits}f}, "
            f"{values[-2]:.{digits}f}, {values[-1]:.{digits}f}]")


def write_parameter_report(parameters, path):
    horizon = parameters["time_horizon"]
    with open(path, "w", encoding="utf-8") as report:
        report.write("<=============== Report File ===============>\n\n")
        report.write("<====== Parameters Start ======>\n")
        report.write(f"num_nodes: {parameters['num_nodes']}\n")
        np.set_printoptions(precision=3, suppress=True, formatter={"int": format_millions})
        report.write(f"pop: {parameters['pop']}\n")
        report.write(f"I0: {parameters['I0']}\n")
        report.write(f"time_horizon: [{horizon[0]}, {horizon[1]}, ..., {horizon[-1]}]\n")
        report.write(f"gammar: {parameters['gammar']}\n")
        report.write(f"gammad: {parameters['gammad']}\n")
        np.set_printoptions(precision=4, suppress=True)
        report.write(f"beta:\n{parameters['beta']}\n")
        report.write(f"lambda_params:\n{parameters['lambda_params']}\n")
        report.write(f"theta_params:\n{parameters['theta_params']}\n")
        report.write("<====== Parameters End ======>\n\n")


def write_simulation_report(parameters, states, path):
    with open(path, "a", encoding="utf-8") as report:
        report.write("<====== Simulation Start ======>\n")
        report.write(f"time_horizon: {format_ends(parameters['time_horizon'], 0)}\n")
        for node in range(parameters["num_nodes"]):
            report.write(f"Node: {node + 1}\n")
            for key in ("S", "I", "R", "D"):
                report.write(f"{key}_final: {format_ends(states[key][:, node], 1)}\n")
        report.write("<====== Simulation End ======>\n\n")


def write_optimization_report(parameters, scores, lam, theta, seconds, path):
    streams = ["I", "R", "D"]
    with open(path, "a", encoding="utf-8") as report:
        report.write("<====== Optimization Start ======>\n")
        if seconds > 60:
            report.write(f"Time taken: {seconds / 60:.2f}(min)\n")
        else:
            report.write(f"Time taken: {seconds:.2f}(s)\n")
        for node in range(parameters["num_nodes"]):
            report.write(f"Node: {node + 1} - objective score: {scores[node]:.6f} \n")
            if "lambda_params" in parameters:
                report.write("Stream | Lambda(Real) | Theta(Real)\n")
                for stream in range(len(streams)):
                    report.write(f"{streams[stream]} | "
                                 f"{lam[node, stream]:.4f} ({parameters['lambda_params'][node, stream]:.4f}) | "
                                 f"{theta[node, stream]:.4f} ({parameters['theta_params'][node, stream]:.4f})\n")
            else:
                report.write("Stream | Lambda | Theta\n")
                for stream in range(len(streams)):
                    report.write(f"{streams[stream]} | {lam[node, stream]:.4f} | {theta[node, stream]:.4f} \n")
        report.write("<====== Optimization End ======>\n\n")


def ranks_from_one(ranking):
    return np.array(ranking) + 1


def write_influence_report(rankings, scores, path):
    with open(path, "a", encoding="utf-8") as report:
        report.write("<====== Influence Scores Start ======>\n")
        np.set_printoptions(threshold=np.inf, linewidth=np.inf)
        report.write(f"Ground Truth Ranking:\n{ranks_from_one(rankings['truth'])}\n")
        report.write(f"Noisy Data Ranking: {scores['spearman_noisy_vs_truth']:.6f}\n"
                     f"{ranks_from_one(rankings['noisy'])}\n")
        report.write(f"Recovered Data Ranking: {scores['spearman_recovered_vs_truth']:.6f}\n"
                     f"{ranks_from_one(rankings['recovered'])}\n")
        report.write("<====== Influence Scores End ======>\n\n")


def write_ranking_failure(path, message):
    with open(path, "a", encoding="utf-8") as report:
        report.write(f"\nRANKING_FAILED {message}\n")


def start_ranking_report(num_nodes, path):
    with open(path, "w", encoding="utf-8") as report:
        report.write(f"<=============== Report File for {num_nodes} nodes ===============>\n\n")


def append_ranking_report(rankings, scores, seconds, simulation, delay_retries, path):
    with open(path, "a", encoding="utf-8") as report:
        report.write(f"\n=== Simulation number {simulation + 1} that took {seconds:.2f}s ===\n")
        report.write(f"Delay redraws per node: {delay_retries.tolist()}\n")
        np.set_printoptions(threshold=np.inf, linewidth=np.inf)
        report.write(f"Ground Truth Ranking:\t{ranks_from_one(rankings['truth'])}\n")
        report.write(f"Noisy Data Ranking:\t{ranks_from_one(rankings['noisy'])}\n")
        report.write(f"Recovered Data Ranking:\t{ranks_from_one(rankings['recovered'])}\n")
        report.write("SCORES_START\n")
        for key in scores:
            report.write(f"{key}={scores[key]:.6f}\n")
        report.write("SCORES_END\n\n")
