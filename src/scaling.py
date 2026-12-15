import csv

from tqdm import tqdm

from config import A6_NODE_COUNTS, A6_RESULTS, A6_TOPOLOGY, WORKERS
from data_io import make_dir
from delay import inject_reporting_delay
from networks import build_parameters
from reconstruction import reconstruct_from_reported
from reports import write_parameter_report
from simulation import generate_ground_truth


def time_reconstruction(num_nodes):
    address = A6_RESULTS / f"{A6_TOPOLOGY}_n{num_nodes}"
    make_dir(address)
    parameters = build_parameters(num_nodes, A6_TOPOLOGY)
    write_parameter_report(parameters, address / "report.txt")
    ground = generate_ground_truth(parameters, address)
    reported = inject_reporting_delay(parameters, ground, address)
    _, seconds = reconstruct_from_reported(parameters, reported, address, workers=WORKERS)
    return seconds


def run_scaling():
    make_dir(A6_RESULTS)
    with open(A6_RESULTS / "scaling.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["num_nodes", "seconds", "minutes", "seconds_per_node"])
        for num_nodes in tqdm(A6_NODE_COUNTS, desc="Network sizes"):
            seconds = time_reconstruction(num_nodes)
            writer.writerow([num_nodes, seconds, seconds / 60.0, seconds / num_nodes])
            handle.flush()
