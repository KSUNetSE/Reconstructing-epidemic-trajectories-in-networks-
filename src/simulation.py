import numpy as np

from data_io import save_npz
from reports import write_simulation_report


def daily_sird(parameters):
    days = len(parameters["time_horizon"])
    population = parameters["pop"]
    nodes = len(population)
    S, I, R, D = np.zeros((4, days, nodes))
    I[0] = parameters["I0"]
    S[0] = population - I[0]
    incidence, recoveries, deaths = np.zeros((3, days - 1, nodes))
    for day in range(days - 1):
        infection_probability = np.minimum((parameters["beta"] @ I[day]) / population, 1.0)
        incidence[day] = S[day] * infection_probability
        recoveries[day] = parameters["gammar"] * I[day]
        deaths[day] = parameters["gammad"] * I[day]
        S[day + 1] = S[day] - incidence[day]
        I[day + 1] = I[day] + incidence[day] - recoveries[day] - deaths[day]
        R[day + 1] = R[day] + recoveries[day]
        D[day + 1] = D[day] + deaths[day]
    incidence[0] += I[0]
    states = {"S": S, "I": I, "R": R, "D": D}
    daily = {"I": I[1:], "R": recoveries, "D": deaths, "incidence": incidence}
    return states, daily


def generate_ground_truth(parameters, address=None):
    states, daily = daily_sird(parameters)
    if address is not None:
        save_npz(address / "ground_truth.npz", states)
        save_npz(address / "ground_truth_daily.npz", daily)
        write_simulation_report(parameters, states, address / "report.txt")
    return daily
