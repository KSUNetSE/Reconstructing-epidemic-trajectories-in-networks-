from pathlib import Path

SRC = Path(__file__).resolve().parent
DATA = SRC / "data"
RESULTS = SRC.parent / "results"
FIGURES = RESULTS / "figures"
A1_RESULTS = RESULTS / "a1"
A2_RESULTS = RESULTS / "a2"
A3_RESULTS = RESULTS / "a3"
A4_RESULTS = RESULTS / "a4"
A5_RESULTS = RESULTS / "a5"
A6_RESULTS = RESULTS / "a6"

SEED = 42
# Closer to 1 gives a more accurate result.
TARGET = 0.995

WORKERS = 50

MAX_GENERATIONS = 500
POPSIZE = 25
MUTATION = 1.5
RECOMBINATION = 0.2
SEARCH_BOUNDS = [
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
    [0.0, 1.0],
]
DELAY_MEAN_SCALE = 30
EXTRA_DELAY_MEAN = 15
REAL_DATA_PADDING_DAYS = 60
REAL_DATA_ALLOWED_NEGATIVES = 15
SMOOTHING_WINDOW = 7

POPULATION_RANGE = (800_000, 2_500_000)
SELF_INFECTION_RANGE = (0.4, 0.9)
COUPLING_RANGE = (0.0001, 0.0009)
RECOVERY_RATE = 0.2
DEATH_RATE = 0.05
INITIAL_INFECTED_RANGE = (10, 30)
NUM_DAYS = 101
ERDOS_RENYI_P = 0.2
WATTS_STROGATZ_K = 4
WATTS_STROGATZ_P = 0.2
BARABASI_ALBERT_M = 2

MAX_LAG = 7
TOP_K_FRACTION = 0.2
RBO_P = 0.9

A1_SINGLE_TOPOLOGY = "barabasi_albert"
A1_SINGLE_NODES = 3
TOPOLOGIES = ["tree", "erdos_renyi", "watts_strogatz", "barabasi_albert"]
A1_NODE_COUNTS = [5, 10, 15, 25, 50]
A1_SIMULATIONS = 50

EUROPE_POPULATIONS = {
    "Spain": 47329981,
    "Italy": 59641488,
    "Germany": 83160871,
    "Denmark": 5831404,
    "Turkey": 83614362,
    "Romania": 19392469,
}
AMERICA_POPULATIONS = {
    "US": 331_000_000,
    "Canada": 38_000_000,
    "Mexico": 128_900_000,
    "Brazil": 212_600_000,
    "Argentina": 45_200_000,
    "Chile": 19_120_000,
    "Colombia": 50_880_000,
    "Peru": 32_970_000,
    "Ecuador": 17_640_000,
    "Bolivia": 11_670_000,
    "Paraguay": 7_133_000,
    "Uruguay": 3_474_000,
    "Venezuela": 28_440_000,
    "Guatemala": 17_910_000,
    "Cuba": 11_330_000,
    "Dominican Republic": 10_850_000,
    "Panama": 4_315_000,
    "Costa Rica": 5_094_000,
}

A3_TOPOLOGY = "barabasi_albert"
A3_NODES = 5
A3_REALIZATIONS = 50
FILTERPY_BOUNDS = [
    [[0.01, 20], [0.01, 20], [0.01, 5]],
    [[0.01, 0.99], [0.01, 0.99], [0.01, 0.99]],
]
FILTERPY_STARTS = 5
FILTERPY_MAXITER = 75
FILTERPY_MAXFUN = 1000
FILTERPY_FTOL = 1e-7
FILTERPY_GTOL = 1e-5
VARIANCE_FLOOR = 1e-8
VARIANCE_CEILING = 100.0
COEFFICIENT_FLOOR = 1e-6
COEFFICIENT_CEILING = 100.0
SCALE_FLOOR = 1e-12
INITIAL_LEVEL_VARIANCE = 10.0
INITIAL_TREND_VARIANCE = 1.0
COVARIANCE_TOLERANCE = 1e-12

A4_TOPOLOGY = "erdos_renyi"
A4_REALIZATIONS = 100
A4_BRDD_CAP = 100_000
A4_MA_CAP = 10_000_000
A4_COOLDOWN_SECONDS = 5.0
MA_BATCH_SIZE = 64
MA_REVISION = "6bf453c04f5f7d665909e12a3b9b3d1700e9433f"

A5_TOPOLOGY = "barabasi_albert"
A5_NODES = 3
DISTRIBUTIONS = ["pa", "gamma", "negbin"]
DISTRIBUTION_LABELS = {"pa": "Pólya–Aeppli", "gamma": "Gamma", "negbin": "Neg. Binomial"}
LAMBDA_SCALE = 3.0
THETA_PUSH = 0.9
THETA_PUSH_STRENGTH = 0.6
LAMBDA_CAP = 18.0
THETA_CAP = 0.95
SOLVER_TOPOLOGY = "barabasi_albert"
SOLVER_NODES = 50
F_VALUES = [0.5, 0.8, 1.0, 1.5, 1.9]
CR_VALUES = [0.1, 0.2, 0.5, 0.7, 0.9]

A6_TOPOLOGY = "erdos_renyi"
A6_NODE_COUNTS = [50, 100, 200, 400, 800, 1000]

COLUMN_WIDTH = 3.5
TEXT_WIDTH = 7.16
TOPOLOGY_LABELS = {
    "tree": "Random Tree",
    "erdos_renyi": "Erdős-Rényi",
    "watts_strogatz": "Watts-Strogatz",
    "barabasi_albert": "Barabási-Albert",
}
RANKING_FIGURE_METRICS = ["spearman", "jaccard"]
FIGURE_COUNTRIES = ["Spain", "Romania"]
NATURAL_EARTH_URL = "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip"
EUROPE_MAP_TRIM = (0.09, 0.15, 0.0, 0.03)
AMERICA_MAP_TRIM = (0.12, 0.10, 0.10, 0.10)
