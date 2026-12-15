import random

import networkx as nx
import numpy as np

from config import (BARABASI_ALBERT_M, COUPLING_RANGE, DEATH_RATE, ERDOS_RENYI_P, INITIAL_INFECTED_RANGE, NUM_DAYS,
                    POPULATION_RANGE, RECOVERY_RATE, SEED, SELF_INFECTION_RANGE, WATTS_STROGATZ_K, WATTS_STROGATZ_P)
from delay import draw_delays


def seed_everything(seed):
    np.random.seed(seed)
    random.seed(seed)


def build_graph(num_nodes, topology):
    if topology == "tree":
        return nx.barabasi_albert_graph(num_nodes, m=1)
    if topology == "erdos_renyi":
        graph = nx.erdos_renyi_graph(num_nodes, ERDOS_RENYI_P)
        while not nx.is_connected(graph):
            graph = nx.erdos_renyi_graph(num_nodes, ERDOS_RENYI_P)
        return graph
    if topology == "watts_strogatz":
        graph = nx.watts_strogatz_graph(num_nodes, WATTS_STROGATZ_K, WATTS_STROGATZ_P)
        while not nx.is_connected(graph):
            graph = nx.watts_strogatz_graph(num_nodes, WATTS_STROGATZ_K, WATTS_STROGATZ_P)
        return graph
    return nx.barabasi_albert_graph(num_nodes, BARABASI_ALBERT_M)


def build_beta_matrix(num_nodes, topology):
    beta = np.diag(np.random.uniform(SELF_INFECTION_RANGE[0], SELF_INFECTION_RANGE[1], size=num_nodes))
    graph = build_graph(num_nodes, topology)
    for u, v in graph.edges():
        weight = np.random.uniform(COUPLING_RANGE[0], COUPLING_RANGE[1])
        beta[u, v] = weight
        beta[v, u] = weight
    return beta


def build_parameters(num_nodes, topology, seed=SEED):
    seed_everything(seed)
    population = np.random.randint(POPULATION_RANGE[0], POPULATION_RANGE[1], size=num_nodes)
    beta = build_beta_matrix(num_nodes, topology)
    initial_infected = np.zeros(num_nodes)
    seed_node = np.random.randint(0, num_nodes)
    initial_infected[seed_node] = np.random.randint(INITIAL_INFECTED_RANGE[0], INITIAL_INFECTED_RANGE[1])
    time_horizon = np.linspace(0, NUM_DAYS, NUM_DAYS + 1)
    delays = draw_delays(np.random, num_nodes)
    return {
        "num_nodes": num_nodes,
        "pop": population,
        "I0": initial_infected,
        "time_horizon": time_horizon,
        "beta": beta,
        "gammar": RECOVERY_RATE,
        "gammad": DEATH_RATE,
        "lambda_params": delays["lambda_params"],
        "theta_params": delays["theta_params"],
        "seed": seed,
    }
