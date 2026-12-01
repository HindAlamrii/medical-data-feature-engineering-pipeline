# Medical Data Feature Engineering Pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HindAlamrii/medical-data-feature-engineering-pipeline/blob/main/notebooks/Feature_Engineering_Pipeline.ipynb)

This project prepares a private healthcare dataset for a later regression analysis of LDL Cholesterol. It demonstrates data checks, date-derived predictors, train/test splitting, preprocessing, and univariate feature selection. The repository does not contain the source records, and this project does not fit a predictive model or claim prediction performance.

## Workflow

1. Normalize column names and inspect aggregate data-quality counts.
2. Count duplicate rows for review; do not remove them automatically because repeated clinical measurements may be valid.
3. Exclude missing or non-finite target values, optionally apply documented target bounds, exclude configured identifier columns, and derive year/month/day-of-week from `REGN_DATE` when present.
4. Split rows into 80% training and 20% testing with random seed 42.
5. Fit missing-value imputation, scaling, categorical encoding, and `f_regression` feature selection on training data only. Apply the fitted transformations to the test data. Keep up to 70 features, or all available features when fewer exist.

The default target bounds are disabled. Enable bounds only after checking the dataset documentation and recording a defensible clinical or data-quality rule. The notebook makes a target-distribution plot for inspection; the plot clips its display at the 99th percentile but does not filter observations.

## Project files

- `notebooks/Feature_Engineering_Pipeline.ipynb` - end-to-end exploratory preparation workflow.
- `src/pipeline.py` - reusable preprocessing helpers.
- `report/Healthcare Feature Engineering Pipeline.pdf` - scope, methodology, and limitations.
- `requirements.txt` - Python package requirements.

## Dataset and privacy

The source CSV is private and is not included. Place it at `data/FE1.csv`, or set the `MEDICAL_DATA_PATH` environment variable to its location. Do not commit raw health records, patient identifiers, or processed patient-level exports. The repository ignores common data and environment files.

Example in PowerShell:

```powershell
$env:MEDICAL_DATA_PATH = 'C:\private\FE1.csv'
```

## Setup

Use Python 3.11 or a compatible version, then install the packages:

```bash
pip install -r requirements.txt
```

Open the notebook in Jupyter or use the Colab badge above. In Colab, the public project code is cloned automatically; upload/mount the private CSV and set `MEDICAL_DATA_PATH` to its private path before running the notebook. The notebook intentionally has no saved data outputs.

## Reproducibility notes

No updated numeric dataset results are published because the source CSV is not part of this repository. Historical counts in earlier drafts were not independently revalidated and are not presented as current results here. No predictive model was trained, and no accuracy, RMSE, or other prediction metric is available from this pipeline.
