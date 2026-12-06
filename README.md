# Cart Abandonment Prediction

Course project for the UChicago MS in Applied Data Science, Statistical Models.

## Goal

Predict the probability that a shopping session with at least one add-to-cart ends **without a purchase** (cart abandonment), using logistic regression. The course rubric requires a model from the Linear, Logistic, Poisson or Gamma family.

## Data

- **Source:** Google Analytics sample data from the Google Merchandise Store, BigQuery public dataset `bigquery-public-data.google_analytics_sample` (tables `ga_sessions_*`), August 1, 2016 to August 1, 2017.
- **Grain:** one row per session that has at least one add-to-cart event.
- **Label:** `abandoned = 1` if the session has no transaction, else `0`.
- **Extraction SQL:** [`sql/cart_abandonment_sessions.sql`](sql/cart_abandonment_sessions.sql)
- **Column definitions and processing decisions:** [`data/processed/DATA_DICTIONARY.md`](data/processed/DATA_DICTIONARY.md)

The raw CSV export (`data/raw/`) is not committed. The cleaned file `data/processed/sessions_labeled_v3.parquet` is committed, so you only need the repo.

## Loading the data

Always load through the shared loader so everyone gets the same types (IDs as strings, `date` as a datetime):

```python
import sys; sys.path.append("..")   # when running from notebooks/
from src.load_data import load_sessions

df = load_sessions()
```

Setup:

```bash
pip install -r requirements.txt
```

## Repo structure

```
data/
  raw/           # BigQuery CSV export (local only, not committed)
  processed/     # cleaned parquet + DATA_DICTIONARY.md (committed)
notebooks/       # 00_extract_bigquery (data lead only), 01_data_prep, 02_eda, 03_features, 04_modeling, 05_interpretation
src/             # shared code: load_data.py, build_dataset.py, features.py, modeling.py
sql/             # BigQuery extraction query
outputs/         # figures and tables for the report (eda/, modeling/, interpretation/)
REPORT_DRAFT.md  # interpretation findings + recommendations + report/slide outline
```

Please clear notebook outputs before committing to keep diffs small.

## Team roles

| Person | Role |
|---|---|
| Teresa Wang | Data lead: extraction, cleaning, shared dataset |
| Travis Cui | Exploratory data analysis |
| Tianrun Liao | Feature engineering and leakage checks |
| Zijin Wu | Modeling: baseline, three models, evaluation, calibration |
| Kevin Huang | Interpretation (SHAP, recommendations) and project management |
