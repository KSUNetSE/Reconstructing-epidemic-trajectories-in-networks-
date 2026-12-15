import numpy as np
import pandas as pd

from config import A2_RESULTS, WORKERS, AMERICA_POPULATIONS, DATA, EUROPE_POPULATIONS
from data_io import make_dir, save_npz
from delay import active_reports
from ranking import rank_by_influence
from reconstruction import reconstruct_from_reported


def read_sheet(path, sheet):
    table = pd.read_excel(path, sheet_name=sheet, header=None, engine="openpyxl")
    dates = pd.to_datetime(table.iloc[0, :], errors="coerce")
    counts = pd.to_numeric(table.iloc[1, :], errors="coerce")
    dates = dates[dates.notna()]
    series = pd.Series(counts.loc[dates.index].to_numpy(dtype=float), index=dates)
    series.index = pd.to_datetime(series.index).normalize()
    series = series.sort_index().resample("D").sum()
    full_index = pd.date_range(series.index.min(), series.index.max(), freq="D")
    return series.reindex(full_index, fill_value=0.0)


def read_europe(names):
    countries = []
    for name in names:
        path = DATA / "europe" / f"{name}.xlsx"
        infected = read_sheet(path, "number of daily infected cases")
        countries.append({
            "name": name,
            "dates": infected.index,
            "I": infected,
            "R": read_sheet(path, "number of daily recovered cases"),
            "D": read_sheet(path, "number of daily death cases"),
        })
    return countries


def read_america(names):
    tables = {}
    for key in ("I", "R", "D"):
        table = pd.read_csv(DATA / "america" / f"{key}.csv", index_col=0, parse_dates=True)
        table.index = table.index.normalize()
        tables[key] = table
    countries = []
    for name in names:
        countries.append({
            "name": name,
            "dates": tables["I"].index,
            "I": tables["I"][name].astype(float),
            "R": tables["R"][name].astype(float),
            "D": tables["D"][name].astype(float),
        })
    return countries


def align_countries(countries, populations, output_dir):
    first_day = countries[0]["dates"].min()
    last_day = countries[0]["dates"].max()
    for country in countries:
        first_day = min(first_day, country["dates"].min())
        last_day = max(last_day, country["dates"].max())
    timeline = pd.date_range(first_day, last_day, freq="D")
    num_nodes = len(countries)
    data = {}
    for key in ("I", "R", "D"):
        data[key] = np.zeros((len(timeline), num_nodes))
    population = np.zeros(num_nodes)
    names = []
    first_dates = []
    last_dates = []
    for node in range(num_nodes):
        country = countries[node]
        first_dates.append(country["dates"].min().strftime("%Y-%m-%d"))
        last_dates.append(country["dates"].max().strftime("%Y-%m-%d"))
        for key in ("I", "R", "D"):
            data[key][:, node] = country[key].reindex(timeline, fill_value=0.0).to_numpy()
        names.append(country["name"])
        population[node] = populations[country["name"]]
    parameters = {
        "num_nodes": num_nodes,
        "country_names": names,
        "pop": population,
        "time_horizon": np.arange(len(timeline)),
        "dates": timeline.strftime("%Y-%m-%d").tolist(),
        "country_min_dates": first_dates,
        "country_max_dates": last_dates,
        "global_min_date": first_day.strftime("%Y-%m-%d"),
        "global_max_date": last_day.strftime("%Y-%m-%d"),
    }
    save_npz(output_dir / "parameters.npz", parameters)
    save_npz(output_dir / "real_daily.npz", data)
    return parameters, data


def country_ranges(parameters):
    first_day = pd.Timestamp(parameters["global_min_date"])
    ranges = []
    for start, end in zip(parameters["country_min_dates"], parameters["country_max_dates"]):
        ranges.append(((pd.Timestamp(start) - first_day).days, (pd.Timestamp(end) - first_day).days + 1))
    return ranges


def rank_countries(parameters, reported, inferred, output_dir):
    path = output_dir / "ranking_inferred.txt"
    names = np.asarray(parameters["country_names"])
    missing = ~np.isfinite(inferred["I"]).all(axis=0)
    if missing.any():
        message = f"Skipping regional ranking: no admissible reconstruction for {', '.join(names[missing])}."
        path.write_text(message + "\n", encoding="utf-8")
        print(message)
        return
    with path.open("w", encoding="utf-8") as report:
        report.write("Reported ranking: " + ", ".join(names[rank_by_influence(reported["I"])]) + "\n")
        report.write("Reconstructed ranking: " + ", ".join(names[rank_by_influence(inferred["I"])]) + "\n")


def run_region(populations, countries, output_dir):
    make_dir(output_dir)
    parameters, data = align_countries(countries, populations, output_dir)
    (output_dir / "report.txt").write_text("", encoding="utf-8")
    inferred, _ = reconstruct_from_reported(parameters, data, output_dir, ranges=country_ranges(parameters),
                                            workers=WORKERS)
    rank_countries(parameters, active_reports(data), inferred, output_dir)


def run_europe():
    run_region(EUROPE_POPULATIONS, read_europe(list(EUROPE_POPULATIONS)), A2_RESULTS / "europe")


def run_america():
    run_region(AMERICA_POPULATIONS, read_america(list(AMERICA_POPULATIONS)), A2_RESULTS / "americas")
