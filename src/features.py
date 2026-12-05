"""Model-ready features for the cart abandonment logistic regression.

Usage (from a notebook in notebooks/):

    import sys; sys.path.append("..")
    from src.load_data import load_sessions
    from src.features import make_features, MAIN_FEATURES

    feats = make_features(load_sessions())
    train = feats[feats["split"] == "train"]

Every feature describes the session at its first add-to-cart, the same prediction moment
as the dataset (see data/processed/DATA_DICTIONARY.md). Column definitions, baselines and
the train-split evidence for each rule are in data/processed/FEATURES.md.

Rules that depend on the data (which levels to keep, bin edges) were set on the train split
only and are frozen below as constants, so train and test go through exactly the same
function. Two kinds of rules:
  * count-based (no label): channel and os keep a level if it has at least
    MIN_LEVEL_SESSIONS train sessions;
  * chosen with the train abandonment rates (the label): geo (US / Canada / Other), the
    browser threshold, the os "Other" merge, and the visit / quantity / hour bins.
All rules were set once on the whole train split, before any cross-validation, so CV
estimates computed on train are very slightly optimistic. The test split was not used.
notebooks/03_features.ipynb re-derives the count-based lists and asserts the documented
train counts.

Categorical features are pandas Categoricals whose FIRST category is the baseline, so a
statsmodels formula such as `abandoned ~ geo + channel + ...` and
`pd.get_dummies(..., drop_first=True)` use the documented reference levels without extra
arguments. sklearn's OneHotEncoder sorts levels alphabetically unless you pass
`categories=`; see data/processed/FEATURES.md.
"""

import numpy as np
import pandas as pd

KEY_COLS = ["fullVisitorId", "visitId", "split", "abandoned"]

# A level is kept if it has at least this many train sessions; smaller levels are merged.
MIN_LEVEL_SESSIONS = 100

# ---------------------------------------------------------------------------
# Level lists (derived from split == "train"; counts are train sessions)
# ---------------------------------------------------------------------------

# country -> geo. United States 26,970; Canada 1,902; everything else 11,225 combined.
GEO_LEVELS = ["US", "Canada", "Other"]

# channelGrouping. Every level has >= 100 train sessions except "(Other)" (4 sessions),
# which is merged into "Display". Baseline: Organic Search, the largest level (17,801).
CHANNEL_LEVELS = ["Organic Search", "Referral", "Direct", "Paid Search", "Social",
                  "Affiliates", "Display"]
CHANNEL_MERGE = {"(Other)": "Display"}

# device: desktop 32,420; mobile 6,702; tablet 975.
DEVICE_LEVELS = ["desktop", "mobile", "tablet"]

# os (alternative feature). Kept: the 6 levels with >= 100 train sessions.
# The remaining 5 levels ((not set) 82, Windows Phone 12, Samsung 5, BlackBerry 3,
# Nintendo Wii 1) have 103 train sessions but only 1 purchase together, which is too thin
# for a level of its own (separation inside CV folds). They are merged into Android, the
# largest mobile level, as "Android/Other" (3,895 sessions, 91.5% abandoned).
OS_KEEP = ["Macintosh", "Windows", "Android", "iOS", "Chrome OS", "Linux"]
OS_OTHER = "Android/Other"
OS_LEVELS = ["Macintosh", "Windows", OS_OTHER, "iOS", "Chrome OS", "Linux"]

# browser (alternative feature). Uses a higher threshold than the other variables:
# kept are the 5 levels with >= BROWSER_MIN_SESSIONS train sessions. Every other level
# becomes "Other" (702 train sessions). With the usual threshold of 100, four more levels
# would be kept (Android Webview 188, Safari (in-app) 150, Opera 131, Opera Mini 104); they
# have 0-4 purchases each, and Opera Mini has none, which would cause separation.
BROWSER_MIN_SESSIONS = 300
BROWSER_KEEP = ["Chrome", "Safari", "Firefox", "Internet Explorer", "Edge"]
BROWSER_LEVELS = BROWSER_KEEP + ["Other"]

# ---------------------------------------------------------------------------
# Bins
# ---------------------------------------------------------------------------

# visitNumber: 1 / 2 / 3+. Train abandonment: 86.3% / 73.8% / 68.2% (3-5) and 68.3% (6+),
# so 3 and above are pooled.
VISIT_LEVELS = ["1", "2", "3+"]

# Implied quantity of the first add-to-cart: 1 / 2-5 / 6+.
QTY_LEVELS = ["1", "2-5", "6+"]

# start_hour (US Pacific): night / morning / afternoon / evening. Baseline: morning.
HOUR_EDGES = [-1, 5, 11, 17, 23]
HOUR_LABELS = ["0-5", "6-11", "12-17", "18-23"]
HOUR_LEVELS = ["6-11", "0-5", "12-17", "18-23"]   # baseline first

# start_dow uses BigQuery DAYOFWEEK: 1 = Sunday ... 7 = Saturday.
WEEKEND_DOW = [1, 7]

# ---------------------------------------------------------------------------
# Feature lists
# ---------------------------------------------------------------------------

BASELINES = {
    "geo": "US",
    "channel": "Organic Search",
    "device": "desktop",
    "visit_bin": "1",
    "qty_bin": "1",
    "hour_bin": "6-11",
    "os_grp": "Macintosh",
    "browser_grp": "Chrome",
}

# Recommended main-effects set. One form per source variable, no redundant pairs.
MAIN_FEATURES = [
    "geo", "channel", "device", "visit_bin",
    "log_price", "qty_bin", "log_views", "log_seconds",
    "hour_bin", "is_weekend", "is_december",
]

# Built for interactions (e.g. device x is_us) and model comparison. Do not add these to
# MAIN_FEATURES as extra main effects: each one duplicates a main feature.
#   is_us       = (geo == "US")
#   os_grp      instead of device (OS is nested in device)
#   browser_grp instead of device
#   log_value   instead of log_price + qty_bin (log_value = log_price + log(quantity))
#   log_pages   instead of log_seconds (Spearman 0.68)
#   log_visit   instead of visit_bin
ALT_FEATURES = ["is_us", "os_grp", "browser_grp", "log_value", "log_pages", "log_visit"]

# Visitor-history features. NOT in MAIN_FEATURES: they use the labels of the same visitor's
# earlier sessions, which is a new kind of input beyond the data dictionary and needs the
# team's agreement first. Only built when make_features(..., include_history=True).
HISTORY_FEATURES = ["prior_atc_sessions", "prior_purchases"]


def _categorical(values: pd.Series, levels: list[str], name: str) -> pd.Series:
    """Categorical with a fixed level order; fails loudly on an unexpected level."""
    unknown = set(values.unique()) - set(levels)
    if unknown:
        raise ValueError(f"{name}: unexpected levels {sorted(unknown)}; update src/features.py")
    return pd.Categorical(values, categories=levels)


def first_atc_quantity(df: pd.DataFrame) -> pd.Series:
    """Units added in the first add-to-cart: value / unit price, an integer from 1 to 100."""
    qty = (df["first_atc_value_usd"] / df["first_atc_avg_price_usd"]).round().astype(int)
    if not qty.between(1, 100).all():
        raise ValueError("implied quantity outside 1-100; check the input data")
    return qty


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Counts over the same visitor's STRICTLY EARLIER sessions in the data.

    Sessions are ordered by visitId, which is the GA session start time in Unix seconds.
    visitNumber is not used for ordering: it resets for some visitors (56 sessions in the
    full table, 41 in train, where it does not increase with start time).

      prior_atc_sessions: earlier sessions with an add-to-cart (every row in the data has one)
      prior_purchases:    earlier sessions that ended in a purchase

    The data starts on 2016-08-01, so history before that date is not seen, and sessions
    without an add-to-cart are not in the data. prior_purchases is therefore a lower bound
    on the visitor's real purchase count.

    "Strictly earlier start" is a close proxy for "outcome already known": an earlier
    session that is still running could purchase after the current one starts. This is
    rare (in train, 2 earlier purchasing sessions start less than 30 minutes before the
    next session of the same visitor).

    The train/test split is by visitor, so a visitor's history never crosses splits; the
    function checks this. Run it on the full table (train and test together) or on one
    split; the result is the same.
    """
    if df.groupby("fullVisitorId")["split"].nunique().max() > 1:
        raise ValueError("a visitor is in both splits; history features would leak across splits")
    start = df["visitId"].astype("int64")
    order = (pd.DataFrame({"fullVisitorId": df["fullVisitorId"], "start": start})
             .sort_values(["fullVisitorId", "start"], kind="stable").index)
    ordered = df.loc[order]
    if ordered.duplicated(["fullVisitorId", "visitId"]).any():
        raise ValueError("duplicate (fullVisitorId, visitId); history order is ambiguous")
    by_visitor = ordered.groupby("fullVisitorId", sort=False)
    purchased = 1 - ordered["abandoned"]
    out = pd.DataFrame(index=ordered.index)
    out["prior_atc_sessions"] = by_visitor.cumcount()
    # cumulative purchases up to and including this session, minus this session's own label
    out["prior_purchases"] = purchased.groupby(ordered["fullVisitorId"], sort=False).cumsum() - purchased
    return out.loc[df.index].astype(int)


def make_features(df: pd.DataFrame, include_history: bool = False) -> pd.DataFrame:
    """Build all features from the cleaned session table (load_sessions() output).

    Returns one row per input row, in the same order, with KEY_COLS followed by
    MAIN_FEATURES and ALT_FEATURES (and HISTORY_FEATURES if include_history=True).
    The input index must be unique (load_sessions() returns a RangeIndex).
    """
    if not df.index.is_unique:
        raise ValueError("input index is not unique; call df.reset_index(drop=True) first")
    out = df[KEY_COLS].copy()

    # geography
    geo = np.select([df["country"] == "United States", df["country"] == "Canada"],
                    ["US", "Canada"], default="Other")
    out["geo"] = _categorical(pd.Series(geo, index=df.index), GEO_LEVELS, "geo")

    # acquisition and device
    out["channel"] = _categorical(df["channelGrouping"].replace(CHANNEL_MERGE), CHANNEL_LEVELS, "channel")
    out["device"] = _categorical(df["device"], DEVICE_LEVELS, "device")

    # visit history (from GA's visitNumber)
    visit = np.select([df["visitNumber"] == 1, df["visitNumber"] == 2], ["1", "2"], default="3+")
    out["visit_bin"] = _categorical(pd.Series(visit, index=df.index), VISIT_LEVELS, "visit_bin")

    # first add-to-cart: unit price and quantity
    out["log_price"] = np.log(df["first_atc_avg_price_usd"])
    qty = first_atc_quantity(df)
    qty_bin = np.select([qty == 1, qty <= 5], ["1", "2-5"], default="6+")
    out["qty_bin"] = _categorical(pd.Series(qty_bin, index=df.index), QTY_LEVELS, "qty_bin")

    # behavior before the first add-to-cart
    out["log_views"] = np.log1p(df["product_views_before_atc"])
    out["log_seconds"] = np.log1p(df["seconds_to_first_atc"])

    # time
    hour = pd.cut(df["start_hour"], bins=HOUR_EDGES, labels=HOUR_LABELS).astype(str)
    out["hour_bin"] = _categorical(hour, HOUR_LEVELS, "hour_bin")
    out["is_weekend"] = df["start_dow"].isin(WEEKEND_DOW).astype(int)
    out["is_december"] = (df["date"].dt.month == 12).astype(int)

    # alternatives
    out["is_us"] = (out["geo"] == "US").astype(int)
    os_grp = df["os"].where(df["os"].isin(OS_KEEP) & (df["os"] != "Android"), OS_OTHER)
    out["os_grp"] = _categorical(os_grp, OS_LEVELS, "os_grp")
    out["browser_grp"] = _categorical(df["browser"].where(df["browser"].isin(BROWSER_KEEP), "Other"),
                                      BROWSER_LEVELS, "browser_grp")
    out["log_value"] = np.log(df["first_atc_value_usd"])
    out["log_pages"] = np.log1p(df["pages_before_atc"])
    out["log_visit"] = np.log1p(df["visitNumber"])

    if include_history:
        out = out.join(add_history_features(df))

    feature_cols = MAIN_FEATURES + ALT_FEATURES + (HISTORY_FEATURES if include_history else [])
    if out[feature_cols].isna().any().any():
        bad = out[feature_cols].columns[out[feature_cols].isna().any()].tolist()
        raise ValueError(f"missing values in features: {bad}")
    return out[KEY_COLS + feature_cols]
