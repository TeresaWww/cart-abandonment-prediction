# Data Dictionary: `sessions_labeled_v3.parquet`

| | |
|---|---|
| **Rows** | 50,087 sessions from 39,808 visitors |
| **Grain** | One row per GA session with at least one add-to-cart event. Unique key: (`fullVisitorId`, `visitId`) |
| **Period** | 2016-08-01 to 2017-08-01 (all 366 days) |
| **Label** | `abandoned`: 39,976 abandoned (79.8%), 10,111 purchased (20.2%) |
| **Source** | BigQuery `bigquery-public-data.google_analytics_sample.ga_sessions_*` (Google Merchandise Store) |
| **Extraction** | `notebooks/00_extract_bigquery.ipynb` runs `sql/cart_abandonment_sessions.sql` and saves the raw CSV |
| **Cleaning** | `python src/build_dataset.py` (raw CSV → this file) |
| **Split** | `split`: train 40,097 sessions / 31,878 visitors (80%), test 9,990 sessions / 7,930 visitors (20%) |
| **Load with** | `from src.load_data import load_sessions` |

## Prediction moment and leakage

**Every feature describes the session at the moment of its first add-to-cart.** Nothing that happens afterwards (more add-to-carts, checkout pages, the purchase itself) is used. A model trained on this file answers: *"A visitor just added their first item to the cart. How likely are they to leave without buying?"*

**Do not join in anything measured over the whole session** (total pageviews, session duration, total cart value, number of add-to-carts). Those include steps on the way to a purchase and leak the label.

## Columns

### Identifiers

| Column | Type | Description |
|---|---|---|
| `fullVisitorId` | string | GA visitor (cookie) ID, 15–19 digits. **Always a string.** As an integer it loses precision. |
| `visitId` | string | GA session ID. Unique only together with `fullVisitorId`. |

### Session context

| Column | Type | Description |
|---|---|---|
| `date` | datetime64 | Session date, US Pacific time (the GA property's time zone). |
| `visitNumber` | int | Visit count for this visitor, counting all of their sessions, including ones without an add-to-cart. 1 = first visit. Range 1–315. |
| `is_new_visitor` | int (0/1) | 1 if `visitNumber == 1`. |
| `start_hour` | int | Hour the session started, 0–23, US Pacific time. |
| `start_dow` | int | Day of week the session started, BigQuery `DAYOFWEEK` convention: **1 = Sunday … 7 = Saturday**. |

### Acquisition

| Column | Type | Description |
|---|---|---|
| `channelGrouping` | string | GA default channel: Organic Search, Referral, Direct, Paid Search, Social, Affiliates, Display, (Other). **Use this column for traffic channel.** |
| `traffic_source` | string | GA `trafficSource.source`, e.g. google, (direct), youtube.com. 103 levels. |
| `traffic_medium` | string | GA `trafficSource.medium`: (none), organic, referral, cpc, affiliate, cpm, (not set). |

> **Known issue: channel vs. source/medium disagree.** For 21,414 sessions (43%), `channelGrouping` is not Direct but source/medium is `(direct)` / `(none)`. Most of these are Organic Search (8,476) or Referral (12,074), and about half are first-time visitors. The extraction query reads both fields straight from GA without transforming them, so the disagreement is in the GA sample data itself. **Decision: use `channelGrouping` as the traffic-channel variable.** Don't put `channelGrouping` and `traffic_medium` in the same model.

### Device and geography

| Column | Type | Description |
|---|---|---|
| `device` | string | GA `device.deviceCategory`: desktop, mobile, tablet. |
| `os` | string | Operating system (11 levels). |
| `browser` | string | Browser (24 levels). |
| `continent` | string | Continent: Americas, Europe, Asia, Oceania, Africa, (not set). |
| `country` | string | Country (162 levels). |

### Label

| Column | Type | Description |
|---|---|---|
| `abandoned` | int (0/1) | **1 = the session had no transaction** (cart abandoned), 0 = the session had a transaction (`totals.transactions > 0`). |

### Behavior before the first add-to-cart

| Column | Type | Description |
|---|---|---|
| `pages_before_atc` | int | Pageviews before the first add-to-cart hit. Range 0–114. |
| `product_views_before_atc` | int | Product detail views (`eCommerceAction.action_type = '2'`) before the first add-to-cart. Range 0–74. |
| `seconds_to_first_atc` | float | Seconds from session start to the first add-to-cart. Range 0–7,968. |

### Cart at the first add-to-cart

| Column | Type | Description |
|---|---|---|
| `first_atc_value_usd` | float | Value of the first add-to-cart: unit price × quantity, in USD. Range $0.79–$5,249.50, median $17.99. Heavily right-skewed. |
| `first_atc_avg_price_usd` | float | Unit price of the product in the first add-to-cart, in USD. Range $0.79–$250, median $16.99. |

The implied quantity is `first_atc_value_usd / first_atc_avg_price_usd`. It is 1 for about 86% of sessions, and 162 sessions added exactly 100 units, the maximum allowed. Those come from 140 different visitors and some of them purchased, so they look like real bulk orders and are kept.

### Train/test split

| Column | Type | Description |
|---|---|---|
| `split` | string | `"train"` or `"test"`. Fixed 80/20 split **by visitor**: all of a visitor's sessions are on the same side. Abandonment rate: train 79.6%, test 80.5%. |

**Rules for the split:**
- **EDA, feature engineering and model selection (including cross-validation) use only `split == "train"`.**
- **`test` is used once**, to evaluate the final model. Don't look at it before then. Choices made after seeing test results make the reported performance optimistic.
- Cross-validation inside train should also be grouped by `fullVisitorId` (e.g. `GroupKFold`).
- How it's assigned: `md5(fullVisitorId) % 100 < 20` → test. The assignment depends only on the visitor ID, so it is the same on every machine and every rebuild.

## Processing decisions

### In the extraction SQL (`sql/cart_abandonment_sessions.sql`)

1. **Grain:** one row per session with at least one add-to-cart hit (`eCommerceAction.action_type = '3'`).
2. **Label:** `abandoned = 1` if `totals.transactions` is 0 or missing, else 0.
3. **Prices are stored in micros** in GA (`productPrice` = USD × 1,000,000), so they are **divided by 1e6**.
4. **Product quantities outside 1–100 (or missing) are treated as 1**, to guard against corrupt quantity values.
5. **Features are measured up to the first add-to-cart only** (see "Prediction moment and leakage" above). Product list impressions are excluded from the cart columns.
6. **Times** (`start_hour`, `start_dow`) are computed from `visitStartTime` in `America/Los_Angeles`, the same time zone as GA's `date`.

### In `src/build_dataset.py`

Starting from the raw export of 50,139 rows, 52 rows and 1 column were removed, and the `split` column was added:

| Step | Rows removed | Rationale |
|---|---|---|
| Convert `date` from `YYYYMMDD` integer to datetime | 0 | |
| Drop column `first_atc_n_products` | 0 | It was 1 for every row, because GA records one product per add-to-cart hit. A constant column carries no information. |
| **Merge midnight-split sessions.** GA stores a session that crosses midnight as two rows with the same (`fullVisitorId`, `visitId`) on consecutive dates. We keep the **earlier** row (it contains the real first add-to-cart) and set `abandoned = 0` if **either** half had a transaction. | 41 | 41 pairs. In 7 of them only the after-midnight half had the purchase, so 7 labels were corrected from 1 to 0. |
| Drop sessions with `first_atc_value_usd > 10,000` | 3 | Extreme outliers ($24,750, $14,599, $14,599), all 100 units and abandoned. |
| Drop sessions with `first_atc_value_usd == 0` | 8 | $0 carts with a $0 unit price, likely free or missing-price products. All 8 were abandoned. |
| Add `split` column | 0 | Fixed train/test split by visitor (see "Train/test split" above). |

Nothing was imputed (there are no missing values) and **no new features were created**. Feature engineering happens downstream.

### Version history

| Version | Change |
|---|---|
| v1 | First export. Cart columns (`n_add_to_cart`, `cart_value_usd`, `avg_item_price_usd`) were very likely measured over the whole session, which leaks the label. `cart_value_usd` alone gave AUC 0.657. **Withdrawn, don't use.** |
| v2 | Cart columns redefined at the first add-to-cart (`first_atc_value_usd` alone: AUC 0.592). Every other column is identical to v1 for all 50,139 raw rows. |
| v3 | Added the fixed `split` column. All other columns and rows are identical to v2. |

## Notes for modeling

- **Class imbalance:** 80% of sessions are abandoned. Report AUC, log loss and calibration rather than accuracy.
- **Repeat visitors:** 39,808 visitors share 50,087 sessions, and a few visitors have 20–57 sessions each. Use the provided `split` column rather than making your own split, and group any cross-validation by `fullVisitorId`.
- **Skewed values:** `first_atc_value_usd`, `seconds_to_first_atc` and `pages_before_atc` are right-skewed, so consider log transforms. 486 sessions have `pages_before_atc = 0` and `seconds_to_first_atc = 0` (add-to-cart on the first hit), and 25 have more product views than pages.
- **High-cardinality columns:** `country`, `traffic_source` and `browser` need grouping of rare levels before one-hot encoding.
- **Redundant columns:** `is_new_visitor` is exactly `visitNumber == 1`. `continent` is determined by `country`. Avoid putting both of a pair into the same model unless you intend to.
