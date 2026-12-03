# Well Log Lithology Demo

A small Python demo for working with synthetic well-log data.

## What it does

- Loads `synthetic_well_logs.csv`.
- Plots gamma ray (GR) and bulk density (RHOB) for WELL_A.
- Exports WELL_A curves to `test_well.las` and reads the LAS file back.
- Trains a random forest lithology classifier using WELL_A and WELL_B, then evaluates it on WELL_C. Missing GR/RHOB values are median-imputed.

## Requirements

Install the required packages:

```powershell
python -m pip install pandas matplotlib lasio scikit-learn
```

## Run

Keep `learn.py` and `synthetic_well_logs.csv` in the same folder, then run:

```powershell
python learn.py
```

The script prints the WELL_C accuracy and creates `test_well.las` in the working directory.
