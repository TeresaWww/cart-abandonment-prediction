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
notebooks/       # 00_extract_bigquery (data lead only: BigQuery -> raw CSV), 01_data_prep, ...
src/             # shared code: load_data.py (loader), build_dataset.py (raw CSV -> parquet)
sql/             # BigQuery extraction query
outputs/         # figures and tables for the report
```

Please clear notebook outputs before committing to keep diffs small.

## Team roles

| Person | Role |
|---|---|
| Person 1 | Data lead: extraction, cleaning, shared dataset |
| Person 2 | Exploratory data analysis |
| Person 3 | Feature engineering |
| Person 4 | Modeling |
| Person 5 | Interpretation and project management |
