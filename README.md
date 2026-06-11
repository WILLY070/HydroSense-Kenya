# HydroSense-Kenya 
**Automated Agricultural Monitoring and Optimization System**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)
![Pytest](https://img.shields.io/badge/Testing-Pytest-success)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## Project Overview
HydroSense-Kenya is a data-driven, mathematically optimized irrigation scheduling system designed to combat agricultural water waste. By leveraging continuous soil moisture dynamics, historical meteorological data, and predictive algorithms, this system calculates the mathematical minimum water required to prevent crop stress across a multi-zone farming environment.



---

## Core Scientific Features
This system abandons naive, daily watering schedules in favor of advanced numerical methods:
* **Differential Equation Engines:** Solves continuous soil moisture decay rates using both 1st-Order Euler and highly stable **4th-Order Runge-Kutta (RK4)** methods.
* **Stochastic Weather Modeling:** Utilizes **Monte Carlo simulations** (1,000+ scenarios) to model rainfall volatility and calculate statistical probabilities of crop stress.
* **Resource Optimization:** Deploys a forward-looking algorithm to withhold irrigation until the precise mathematical threshold is reached, maximizing natural rainfall capture.
* **Linear Systems Distribution:** Uses **Matrix Algebra** to safely and efficiently allocate limited tank resources across interconnected farm zones.

---

## Repository Architecture

```text
HydroSense-Kenya/
│
├── data/                      # Data layer
│   ├── raw/                   # Unprocessed sensor and meteorological CSVs
│   └── processed/             # Cleaned, merged, and analysis-ready datasets
│
├── notebooks/                 # Interactive Jupyter environments for analysis
│   ├── Level_4_Data_Analysis.ipynb
│   ├── Level_5_Simulation_and_Optimization.ipynb
│   └── Level_6_Final_Integration.ipynb  # Executive Dashboard & Master Schedule
│
├── src/                       # Object-oriented core modules
│   ├── data_cleaning.py       # Outlier detection and missing value imputation
│   ├── numerical_methods.py   # Matrix solvers and root-finding algorithms (Bisection/Newton)
│   ├── simulation.py          # RK4 ODE solvers and Monte Carlo generators
│   └── optimization.py        # Forward-looking irrigation scheduling engine
│
├── tests/                     # Automated validation suite (Pytest)
│   ├── test_integration.py    # End-to-end pipeline handshakes
│   ├── test_linear_system.py  # Matrix algebra physics constraints
│   ├── test_root_finding.py   # Mathematical edge cases
│   └── test_simulation.py     # ODE and stochastic engine verification
│
├── AI_USE_LOG.md              # Academic transparency and workflow log
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation