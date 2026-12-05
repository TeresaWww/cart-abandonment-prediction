# Feature Dictionary: `src/features.py`

| | |
|---|---|
| **Input** | `sessions_labeled_v3.parquet`, loaded with `load_sessions()` (see `DATA_DICTIONARY.md`) |
| **Build with** | `from src.features import make_features, MAIN_FEATURES` then `feats = make_features(load_sessions())` |
| **Output** | One row per session, same order as the input: `fullVisitorId`, `visitId`, `split`, `abandoned`, then the features below. The input index must be unique |
| **Rules set on** | `split == "train"` only (40,097 sessions, 79.6% abandoned). All numbers on this page are train numbers |
| **Checks** | `notebooks/03_features.ipynb` (train only): count-based level lists and documented counts asserted, rates, VIF, leakage checks. The evidence tables for the rate-based bins are printed, not asserted |

## Prediction moment and leakage

Every feature describes the session **at its first add-to-cart**, the same moment as the dataset. Each feature is a function of columns of the same row, and those columns were checked against `sql/cart_abandonment_sessions.sql`:

- channel, device, geography, `visitNumber` and start time are fixed when the session starts;
- `pages_before_atc` and `product_views_before_atc` count hits before the first add-to-cart hit;
- `seconds_to_first_atc`, value and unit price come from the first add-to-cart hit only.

The only exception is the optional history features (last section), which use the same visitor's **earlier** sessions.

**Rules that depend on the data are frozen constants in `src/features.py`, set on the train split only.** There are two kinds:

| Kind | Rules |
|---|---|
| Count-based, no label | `channel` and `os_grp` keep a level if it has at least 100 train sessions (`MIN_LEVEL_SESSIONS`) |
| Chosen from train abandonment rates (uses the label) | `geo` (US / Canada / Other), the `browser_grp` threshold (300), merging the small OS levels into Android, and the `visit_bin`, `qty_bin` and `hour_bin` bins |

The test split was never used. All rules were fixed once on the whole train split, before any cross-validation, so cross-validated scores on train are very slightly optimistic; the final test evaluation is not affected. After merging, every level of every categorical and binary feature has at least 5 purchases and 5 abandonments in train (fewest: Affiliates, 7 purchases), so no level is close to separation.

Categorical features are pandas Categoricals whose **first category is the baseline**, so a statsmodels formula (`abandoned ~ geo + channel + ...`) and `pd.get_dummies(..., drop_first=True)` use the baselines below without extra arguments. **sklearn's `OneHotEncoder` does not**: it sorts levels alphabetically, so `drop="first"` would drop Canada, Affiliates and `0-5` instead. Pass the level order explicitly:

```python
from sklearn.preprocessing import OneHotEncoder

cats = [c for c in MAIN_FEATURES if isinstance(feats[c].dtype, pd.CategoricalDtype)]
ohe = OneHotEncoder(categories=[list(feats[c].cat.categories) for c in cats], drop="first")
ohe.fit(train[cats].astype(str))
```

If you fit a model on a subset (for example US sessions only) where some level is empty, statsmodels fails with a singular matrix. Call `.cat.remove_unused_categories()` on the categorical columns of that subset first.

## Main features (`MAIN_FEATURES`)

The recommended main-effects set: one form per source variable, no redundant pairs. Dummy-coded, it has 22 columns plus the intercept; the highest VIF is 1.44.

| Feature | Type | Source column | Definition | Baseline / unit | Train evidence |
|---|---|---|---|---|---|
| `geo` | category | `country` | `US` = United States, `Canada`, `Other` = every other country | `US` | US 26,970 sessions, 71.3% abandoned; Canada 1,902, 92.7%; Other 11,225, 97.6%. 94.9% of purchases are from the US |
| `channel` | category | `channelGrouping` | GA channel; `(Other)` (4 sessions) merged into `Display` | `Organic Search` (largest, 86.2%) | Referral 65.3%, Direct 80.7%, Paid Search 79.3%, Social 94.1%, Affiliates 98.9%, Display 76.4% |
| `device` | category | `device` | desktop / mobile / tablet | `desktop` | 77.0% / 91.3% / 88.7% |
| `visit_bin` | category | `visitNumber` | `1`, `2`, `3+` | `1` (first visit) | 86.3% / 73.8% / 68.2%. Visits 3–5 (68.2%) and 6+ (68.3%) are the same, so they are pooled |
| `log_price` | float | `first_atc_avg_price_usd` | `log(price)` | log USD; coefficient × ln 2 = effect of doubling the unit price | Skew 2.4 before, −0.29 after. Weak on its own (single-feature AUC 0.52); see notes |
| `qty_bin` | category | value / price | Units in the first add-to-cart (`round(value / price)`, an integer 1–100): `1`, `2-5`, `6+` | `1` | 82.4% / 67.1% / 56.9%. The 111 sessions with exactly 100 units (73.0%) are in `6+` |
| `log_views` | float | `product_views_before_atc` | `log1p(views)` | log(1 + views) | 15% of sessions have 0 views; skew 8.2 before |
| `log_seconds` | float | `seconds_to_first_atc` | `log1p(seconds)` | log(1 + seconds) | Median 115 s; skew 4.0 before |
| `hour_bin` | category | `start_hour` (US Pacific) | `0-5`, `6-11`, `12-17`, `18-23` | `6-11` | US sessions only: 78.6% / 68.5% / 70.3% / 76.0%, so hour is not only a proxy for geography |
| `is_weekend` | 0/1 | `start_dow` | 1 if Sunday (1) or Saturday (7) | 0 | Sunday 83.0%, Saturday 84.6%, weekdays 77–80% |
| `is_december` | 0/1 | `date` | 1 if the session is in December | 0 | December 73.8%, other months 79–82%. The data has only one December (2016) |

## Alternative features (`ALT_FEATURES`)

Built for interactions and model comparison. Each one **replaces** a main feature; do not add it next to the feature it duplicates.

| Feature | Type | Definition | Use instead of | Why it is not in the main set |
|---|---|---|---|---|
| `is_us` | 0/1 | `geo == "US"` | `geo`, or for interactions such as `device × is_us` | US desktop 68.6% vs. US mobile 85.6%; outside the US every device is 96–99% |
| `os_grp` | category, baseline `Macintosh` | Macintosh, Windows, iOS, Chrome OS, Linux, and `Android/Other`: Android plus the 5 small levels ((not set), Windows Phone, Samsung, BlackBerry, Nintendo Wii; 103 sessions with only 1 purchase, too thin for a level of its own). 3,895 sessions, 91.5% | `device` | OS is nested in device (Android/iOS are mobile or tablet). Within desktop, Mac 72.0% vs. Windows 86.2%, so it can be worth comparing |
| `browser_grp` | category, baseline `Chrome` | Chrome, Safari, Firefox, Internet Explorer, Edge; everything else (702 sessions) → `Other` | `device` | Mostly repeats device and OS. **Threshold 300 sessions, not 100**: four more levels pass 100 (Android Webview 188, Safari (in-app) 150, Opera 131, Opera Mini 104) but have 0–4 purchases each, and Opera Mini has none, which would cause separation |
| `log_value` | float | `log(first_atc_value_usd)` | `log_price` + `qty_bin` | `log_value = log_price + log(quantity)`, so the three cannot all go in one model. Stronger on its own (AUC 0.59, monotone) because it includes quantity |
| `log_pages` | float | `log1p(pages_before_atc)` | `log_seconds` | Spearman 0.68 with seconds and 0.60 with views |
| `log_visit` | float | `log1p(visitNumber)` | `visit_bin` | Same information; the bins are easier to explain |

**Not used at all:** `traffic_source` (94 levels; disagrees with the channel for 43% of sessions), `traffic_medium` (the data dictionary says not to use it with the channel), `continent` and raw `country` (replaced by `geo`; country has 159 levels, 126 with fewer than 100 sessions and 93 with no purchase), `is_new_visitor` (contained in `visit_bin`), raw `date`, and the ID columns.

## Optional history features (`HISTORY_FEATURES`, pending team agreement)

Built only with `make_features(df, include_history=True)`. **Not in `MAIN_FEATURES`**: they use the outcomes of the same visitor's earlier sessions, an input beyond the data dictionary, so the team should agree before using them.

| Feature | Definition | Train evidence |
|---|---|---|
| `prior_atc_sessions` | Number of this visitor's earlier sessions in the data (every row has an add-to-cart) | 0 earlier: 83.9%; 1: 64.6%. 51% of returning-visitor sessions (`visitNumber` > 1) have no earlier add-to-cart session, so this is not the same as `visitNumber` |
| `prior_purchases` | Number of those earlier sessions that ended in a purchase | 0: 81.3% (38,185 sessions); 1: 49.0%; 2+: 37.8% |

How they are built and why they don't leak:

- Sessions are ordered by `visitId`, which is the GA session start time in Unix seconds (it matches `date` and `start_hour` for 99.9% of sessions; for the other 72, 66 have a `visitId` just before midnight and a `date` / `start_hour` just after it). Only **strictly earlier** sessions are counted, so the current session's own outcome is never used. "Earlier start" is a close proxy for "outcome already known": an earlier session could still be running and purchase after the current one starts. This is rare: in train, 2 earlier purchasing sessions start less than 30 minutes before the visitor's next session.
- `visitNumber` is not used for ordering because it resets for some visitors (56 sessions in the full table, 41 in train, where it does not increase with start time).
- The train/test split is by visitor, so a visitor's history never crosses splits (the function checks this). The same holds for GroupKFold by `fullVisitorId`.
- The notebook recomputes both features by brute force for 300 repeat visitors and checks that they match.

Limitations: the data starts on 2016-08-01, so earlier history is not seen, and sessions without an add-to-cart are not in the data. `prior_purchases` is a lower bound on the visitor's real number of purchases.

## Notes for modeling

- No single feature is suspiciously strong: the highest single-feature AUC on train is 0.68 (`geo`).
- `log_price` is weak and not monotone on its own; most of the first-item signal is in `qty_bin` (or in `log_value` if you use that instead). Check its shape in the full model rather than dropping it on the univariate result.
- `log_views` and `log_seconds` are weak signals (AUC about 0.52–0.53), as the EDA found.
- Use GroupKFold by `fullVisitorId` for cross-validation, and use the test split once, for the final model.
