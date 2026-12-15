import csv

from tqdm import tqdm

from config import (A5_NODES, A5_RESULTS, A5_TOPOLOGY, WORKERS, CR_VALUES, DISTRIBUTION_LABELS, DISTRIBUTIONS,
                    F_VALUES, MUTATION, RECOMBINATION, SEED, SOLVER_NODES, SOLVER_TOPOLOGY)
from data_io import make_dir, save_npz
from delay import active_reports, amplify_delays, generate_delayed_reports, inject_reporting_delay
from metrics import reconstruction_fidelity
from networks import build_parameters
from reconstruction import fit_delay_params, reconstruct_from_reported, reconstruct_series
from reports import write_parameter_report
from simulation import generate_ground_truth

COMPARTMENTS = ["I", "R", "D"]


def write_fidelity_report(summary, path):
    lines = [
        "SENSITIVITY OF DISTRIBUTION — Stage-1 reconstruction fidelity",
        f"Topology: {A5_TOPOLOGY} | Nodes: {A5_NODES}",
        "Non-PA delays are moment-matched (same mean & variance) to the PA kernel they",
        "replace; reconstruction always assumes Pólya–Aeppli. Higher corr / lower nrmse = better.",
        "'No correction' is the raw reported (delayed) series vs. truth — the baseline the",
        "reconstruction must beat. 'Reconstructed' is the PA-deconvolved series vs. truth.",
        "=" * 90,
    ]
    header = f"{'Distribution':<16}{'Stage':<16}"
    for key in COMPARTMENTS:
        header += f"{key + '_corr':>9}"
    for key in COMPARTMENTS:
        header += f"{key + '_nrmse':>10}"
    header += f"{'corr':>8}{'nrmse':>9}"
    lines.append(header)
    lines.append("-" * 90)
    for distribution in summary:
        for stage, label in (("reported", "No correction"), ("inferred", "Reconstructed")):
            per_compartment, corr, nrmse = summary[distribution][stage]
            row = f"{DISTRIBUTION_LABELS[distribution]:<16}{label:<16}"
            for key in COMPARTMENTS:
                row += f"{per_compartment[key]['corr']:>9.3f}"
            for key in COMPARTMENTS:
                row += f"{per_compartment[key]['nrmse']:>10.3f}"
            row += f"{corr:>8.3f}{nrmse:>9.3f}"
            lines.append(row)
        lines.append("-" * 90)
    with open(path, "w", encoding="utf-8") as report:
        report.write("\n".join(lines) + "\n")


def run_distribution_sensitivity():
    base = A5_RESULTS / "distribution" / f"{A5_TOPOLOGY}_{A5_NODES}"
    make_dir(base)
    parameters = build_parameters(A5_NODES, A5_TOPOLOGY)
    write_parameter_report(parameters, base / "report.txt")
    ground = generate_ground_truth(parameters, base)
    amplify_delays(parameters)
    reports = generate_delayed_reports(parameters, ground, DISTRIBUTIONS, amplify=True)
    save_npz(base / "parameters.npz", parameters)
    summary = {}
    for distribution in tqdm(DISTRIBUTIONS, desc="Delay distributions"):
        address = base / distribution
        make_dir(address)
        save_npz(address / "reported.npz", reports[distribution])
        (address / "report.txt").write_text("", encoding="utf-8")
        inferred, _ = reconstruct_from_reported(parameters, reports[distribution], address, workers=WORKERS)
        summary[distribution] = {
            "inferred": reconstruction_fidelity(ground, inferred),
            "reported": reconstruction_fidelity(ground, active_reports(reports[distribution])),
        }
    write_fidelity_report(summary, base / "fidelity_summary.txt")


def write_sweep_table(results, baseline, delay_retries, path):
    lines = [
        "PARAMETER ROBUSTNESS (C4) — Stage-1 reconstruction fidelity",
        f"Topology: {SOLVER_TOPOLOGY} | Nodes: {SOLVER_NODES}",
        f"Delay redraws per node: {delay_retries}",
        f"OAT sweeps of DE mutation F and recombination C_r around defaults (F={MUTATION}, C_r={RECOMBINATION}).",
        "Fidelity = corr / NRMSE of recovered vs. ground-truth latent series,",
        "averaged over nodes and compartments.",
        "corr: higher is better | NRMSE: lower is better.",
        "=" * 44,
        f"{'No correction (reported vs. truth)':<24}{'corr':>10}{'nrmse':>10}",
        f"{'':<24}{baseline['corr']:>10.3f}{baseline['nrmse']:>10.3f}",
    ]
    for which, label, default in (("F", "Mutation factor F", MUTATION), ("Cr", "Recombination C_r", RECOMBINATION)):
        lines.append("-" * 44)
        lines.append(f"{label} sweep (other knob held at default)")
        lines.append(f"{'value':<12}{'corr':>10}{'nrmse':>10}")
        for value in sorted(results[which]):
            mark = ""
            if abs(value - default) < 1e-9:
                mark = "  <- default"
            corr = results[which][value]["corr"]
            nrmse = results[which][value]["nrmse"]
            lines.append(f"{value:<12}{corr:>10.3f}{nrmse:>10.3f}{mark}")
    with open(path, "w", encoding="utf-8") as report:
        report.write("\n".join(lines) + "\n")


def run_solver_sweep():
    directory = A5_RESULTS / "solver"
    make_dir(directory)
    parameters = build_parameters(SOLVER_NODES, SOLVER_TOPOLOGY, seed=SEED)
    ground = generate_ground_truth(parameters)
    reported = inject_reporting_delay(parameters, ground)
    _, baseline_corr, baseline_nrmse = reconstruction_fidelity(ground, active_reports(reported))
    baseline = {"corr": baseline_corr, "nrmse": baseline_nrmse}
    settings = []
    for value in F_VALUES:
        settings.append(("F", value))
    for value in CR_VALUES:
        settings.append(("Cr", value))
    results = {"F": {}, "Cr": {}}
    for which, value in tqdm(settings, desc="Solver settings"):
        mutation = MUTATION
        recombination = RECOMBINATION
        if which == "F":
            mutation = value
        else:
            recombination = value
        lam, theta, _, _ = fit_delay_params(reported, seed=SEED, workers=WORKERS,
                                            mutation=mutation, recombination=recombination)
        inferred = reconstruct_series(reported, lam, theta)
        _, corr, nrmse = reconstruction_fidelity(ground, inferred)
        results[which][value] = {"corr": corr, "nrmse": nrmse}
    with open(directory / "param_robustness.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["which", "value", "corr", "nrmse"])
        for which in ("F", "Cr"):
            for value in sorted(results[which]):
                writer.writerow([which, value, results[which][value]["corr"], results[which][value]["nrmse"]])
    with open(directory / "param_robustness_baseline.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["corr", "nrmse"])
        writer.writerow([baseline_corr, baseline_nrmse])
    write_sweep_table(results, baseline, parameters["delay_retries"].tolist(),
                      directory / "param_robustness_summary.txt")
