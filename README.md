# FedSmartGrid

Code and results for *"Is Federated Learning Worth Its Energy? A Resource-Aware Framework for Smart Grid Load
Forecasting on Low-Power IoT Edge Devices"* (J. Ali, Y. Quazi, N. I. Sarkar), submitted to MDPI *Technologies*.

Federated learning (FL) for household day-ahead load forecasting on three simulated IoT device tiers, with
tier-matched model widths (HeteroFL-style), 8-bit updates, energy-budgeted client selection, a benchmark-calibrated
device energy model and an energy-payback analysis. All device energy is **modelled**, not measured on hardware;
every parameter and its source is documented in `energy.py`.

## Data
GoiEner smart meter data, version 1 (CC BY 4.0): https://doi.org/10.5281/zenodo.7362094.
Download `metadata.csv` and `imp-pre.tzst` into a folder `DATA/`. The data are not redistributed here.

## Reproduce
```
pip install torch numpy scipy pandas matplotlib zstandard
python prepare-goiener.py DATA DATA/goiener-2019.npz      # 9,227 households with complete 2019 data
bash run-all.sh DATA/goiener-2019.npz runs 4              # 131 runs, about 3 h on 4 CPU cores
python analyze.py runs DATA/goiener-2019.npz analysis      # tables, statistics, figures
python make-tables.py analysis; python scale-text.py analysis
```

## Contents
| File | Purpose |
|---|---|
| `prepare-goiener.py` | Residential selection (CNAE 9820, 2.0 tariffs, no self-consumption, complete 2019) |
| `flsim.py` | Data windows, MLP forecaster, width slicing, quantisation, selection, FL / local / centralised training |
| `energy.py` | Device energy model and parameter ranges, with sources |
| `analyze.py` | Accuracy, Wilcoxon tests, energy, payback, Latin hypercube sensitivity, figures |
| `results/` | Per-run JSON logs (`runs/`), tables, `stats.json` and the sample-selection counts from the paper |

Tested with Python 3.13, PyTorch 2.15, NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11.

Run logs and tables keep the file names the scripts write (for example `main_ours_n500_s0_u0.0.json`), since `analyze.py` reads them by those names.
