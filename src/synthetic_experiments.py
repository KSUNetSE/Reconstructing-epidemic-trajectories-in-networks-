import numpy as np
from tqdm import tqdm

from config import (A1_NODE_COUNTS, A1_RESULTS, A1_SIMULATIONS, A1_SINGLE_NODES, A1_SINGLE_TOPOLOGY, WORKERS, SEED,
                    TOPOLOGIES)
from data_io import make_dir
from delay import active_reports, inject_reporting_delay
from metrics import compute_ranking_metrics
from networks import build_parameters
from ranking import rank_influential_nodes
from reconstruction import reconstruct_from_reported
from reports import (append_ranking_report, start_ranking_report, write_influence_report, write_parameter_report,
                     write_ranking_failure)
from simulation import generate_ground_truth


def run_single_example():
    address = A1_RESULTS / f"single_{A1_SINGLE_TOPOLOGY}_n{A1_SINGLE_NODES}"
    make_dir(address)
    report = address / "report.txt"
    parameters = build_parameters(A1_SINGLE_NODES, A1_SINGLE_TOPOLOGY)
    write_parameter_report(parameters, report)
    ground = generate_ground_truth(parameters, address)
    reported = inject_reporting_delay(parameters, ground, address)
    inferred, _ = reconstruct_from_reported(parameters, reported, address, workers=WORKERS)
    failed = np.flatnonzero(~np.isfinite(inferred["I"]).all(axis=0)) + 1
    if failed.size:
        message = (f"Ranking failed for {A1_SINGLE_TOPOLOGY}: "
                   f"no admissible reconstruction for nodes {failed.tolist()}.")
        write_ranking_failure(report, message)
        print(message)
        return
    rankings = rank_influential_nodes(ground, active_reports(reported), inferred)
    scores = compute_ranking_metrics(A1_SINGLE_NODES, rankings)
    write_influence_report(rankings, scores, report)


def run_ranking_simulation(topology, num_nodes, simulation, path):
    seeds = np.random.SeedSequence([SEED, TOPOLOGIES.index(topology), num_nodes, simulation])
    while True:
        seed = int(seeds.spawn(1)[0].generate_state(1)[0])
        parameters = build_parameters(num_nodes, topology, seed=seed)
        ground = generate_ground_truth(parameters)
        reported = inject_reporting_delay(parameters, ground)
        inferred, seconds = reconstruct_from_reported(parameters, reported, seed=seed, workers=WORKERS)
        if np.isfinite(inferred["I"]).all():
            break
    rankings = rank_influential_nodes(ground, active_reports(reported), inferred)
    scores = compute_ranking_metrics(num_nodes, rankings)
    append_ranking_report(rankings, scores, seconds, simulation, parameters["delay_retries"], path)


def run_ranking_study():
    make_dir(A1_RESULTS / "ranking")
    for topology in TOPOLOGIES:
        for num_nodes in A1_NODE_COUNTS:
            path = A1_RESULTS / "ranking" / f"{topology}_n{num_nodes}.txt"
            start_ranking_report(num_nodes, path)
            for simulation in tqdm(range(A1_SIMULATIONS), desc=f"{topology} N={num_nodes}"):
                run_ranking_simulation(topology, num_nodes, simulation, path)
