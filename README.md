# Reconstructing epidemic trajectories in networks from delayed surveillance reports

Code and data for the paper "Reconstructing epidemic trajectories in networks from delayed surveillance reports", submitted to `Network Modeling Analysis in Health Informatics and Bioinformatics` (Springer Nature).

## Setup

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

## Running

Run the scripts from the `src` folder:

```bash
cd src
python A1_run_synthetic.py
```

| Script | What it does |
|---|---|
| `A1_run_synthetic.py` | Single-network example and ranking study on synthetic networks |
| `A2_run_real_world.py` | COVID-19 case studies for Europe and the Americas |
| `A3_run_filterpy.py` | Comparison of B-RDD with a Kalman/RTS smoother (FilterPy) |
| `A4_Comparison.py` | Comparison of B-RDD with random search |
| `A5_sensitivity.py` | Sensitivity to the delay distribution and to solver settings |
| `A6_scaling.py` | Runtime as the network size grows |
| `A7_make_paper_figures.py` | Draws the paper figures |

A1 to A6 are independent and save their results in `results/`. A7 plots the figures in `results/figures/`.

All settings, such as seeds, number of workers and experiment sizes, are in `src/config.py`.

## Data

- `src/data/europe/`: daily infected, recovered and death counts for Denmark, Germany, Italy, Romania, Spain and Turkey. Source: L. Ma, "COVID-19 daily infected, recovered and death number in each region", figshare, 2023. [doi:10.6084/m9.figshare.22639519.v1](https://doi.org/10.6084/m9.figshare.22639519.v1)
- `src/data/america/`: daily infected, recovered and death counts for 18 countries in the Americas. Source: Center for Systems Science and Engineering (CSSE) at Johns Hopkins University, "COVID-19 Data Repository: Global Time Series", 2020. [github.com/CSSEGISandData/COVID-19](https://github.com/CSSEGISandData/COVID-19)
