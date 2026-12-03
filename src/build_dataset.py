"""Build data/processed/sessions_labeled_v3.parquet from the raw BigQuery export.

Light cleaning only (no new features). Run from the repo root:

    python src/build_dataset.py

The raw file comes from notebooks/00_extract_bigquery.ipynb (SQL: sql/cart_abandonment_sessions.sql).

Steps, in order (decisions approved by the data lead, see DATA_DICTIONARY.md):
  1. Read the CSV with fullVisitorId / visitId as strings.
  2. Convert `date` (YYYYMMDD int) to datetime.
  3. Drop `first_atc_n_products`: it is always 1 (GA records one product per add-to-cart hit).
  4. Merge midnight-split sessions: GA stores a session that crosses midnight as two
     rows with the same (fullVisitorId, visitId). Keep the earlier row and set
     abandoned = 0 if either half had a transaction.
  5. Drop sessions with first_atc_value_usd > 10,000 (extreme outliers).
  6. Drop sessions with first_atc_value_usd == 0 ($0 carts).
  7. Add a fixed train/test `split` column (80/20, grouped by visitor).
  8. Validate and save.
"""

import hashlib
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "cart_abandonment_sessions_v2.csv"
OUT_PATH = REPO_ROOT / "data" / "processed" / "sessions_labeled_v3.parquet"

ID_COLS = ["fullVisitorId", "visitId"]
CART_COL = "first_atc_value_usd"
CART_VALUE_MAX = 10_000
TEST_PERCENT = 20   # share of visitors assigned to the test set


def assign_split(visitor_id: str) -> str:
    """Deterministic train/test assignment from a hash of the visitor ID.

    The same visitor always lands in the same split, independent of row order, library
    versions or re-exports, so all of a visitor's sessions stay on one side.
    """
    bucket = int(hashlib.md5(visitor_id.encode()).hexdigest(), 16) % 100
    return "test" if bucket < TEST_PERCENT else "train"


def build(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path, dtype={"fullVisitorId": str, "visitId": str})
    n_raw = len(df)
    print(f"raw rows: {n_raw:,}")

    # 2. date -> datetime
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")

    # 3. constant column
    assert df["first_atc_n_products"].eq(1).all(), "first_atc_n_products is no longer constant, so re-check before dropping"
    df = df.drop(columns="first_atc_n_products")
    print("dropped constant column first_atc_n_products")

    # 4. merge midnight-split sessions
    df = df.sort_values(ID_COLS + ["date"], kind="stable")
    any_purchase = df.groupby(ID_COLS)["abandoned"].transform("min")
    is_first = ~df.duplicated(ID_COLS, keep="first")
    labels_fixed = int(((df["abandoned"] == 1) & (any_purchase == 0) & is_first).sum())
    df["abandoned"] = any_purchase
    n_before = len(df)
    df = df[is_first]
    print(f"midnight-split sessions merged: {n_before - len(df):,} rows removed, "
          f"{labels_fixed:,} labels set to 0")

    # 5. extreme carts
    n_before = len(df)
    df = df[df[CART_COL] <= CART_VALUE_MAX]
    print(f"{CART_COL} > {CART_VALUE_MAX:,}: {n_before - len(df):,} rows removed")

    # 6. $0 carts
    n_before = len(df)
    df = df[df[CART_COL] > 0]
    print(f"{CART_COL} == 0: {n_before - len(df):,} rows removed")

    df = df.sort_values(["date", "fullVisitorId", "visitId"]).reset_index(drop=True)

    # 7. fixed train/test split, grouped by visitor
    df["split"] = df["fullVisitorId"].map(assign_split)
    summary = df.groupby("split").agg(sessions=("visitId", "size"),
                                      visitors=("fullVisitorId", "nunique"),
                                      abandonment_rate=("abandoned", "mean"))
    print("split:\n" + summary.round(4).to_string())

    # 8. validation
    assert not df.duplicated(ID_COLS).any()
    assert df.notna().all().all()
    assert df["abandoned"].isin([0, 1]).all()
    assert df.groupby("fullVisitorId")["split"].nunique().max() == 1, "a visitor is in both splits"
    for col in ["seconds_to_first_atc", "pages_before_atc", "product_views_before_atc",
                "first_atc_avg_price_usd", "visitNumber"]:
        assert (df[col] >= 0).all(), col

    print(f"final rows: {len(df):,} ({n_raw - len(df):,} removed in total) | "
          f"abandonment rate: {df['abandoned'].mean():.2%}")
    return df


if __name__ == "__main__":
    sessions = build()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sessions.to_parquet(OUT_PATH, index=False)
    print(f"saved {OUT_PATH.relative_to(REPO_ROOT)}")
