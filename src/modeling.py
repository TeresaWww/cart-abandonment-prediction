"""Helpers for the logistic-regression modeling notebook (notebooks/04_modeling.ipynb).

Maximum-likelihood logistic regression, Forward Selection
with the Deviance Chi-square test (entry threshold 0.05), Tjur's coefficient of
discrimination, odds ratios with confidence intervals, and a confusion matrix at a chosen
probability threshold.

Design matrices are built by hand (dummy columns, baseline = first category of each
categorical in src/features.py) so that main effects and interactions are explicit "terms"
that Forward Selection can add one at a time, and so that train and test get identical columns.
"""

from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src import features as F

US_TERM = "geo(US)"          # US vs. non-US, used as the partner in interactions with geo


# ---------------------------------------------------------------------------
# Design matrices
# ---------------------------------------------------------------------------

def main_effect_columns(feats: pd.DataFrame, features: list[str] = F.MAIN_FEATURES) -> dict[str, pd.DataFrame]:
    """One block of columns per main-effect feature (dummies minus baseline, or the numeric column)."""
    terms = {}
    for f in features:
        if isinstance(feats[f].dtype, pd.CategoricalDtype):
            block = pd.get_dummies(feats[f], prefix=f, drop_first=True, dtype=float)
        else:
            block = feats[[f]].astype(float)
        terms[f] = block
    return terms


def interaction_block(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """All products of a column of block `a` with a column of block `b`."""
    cols = {f"{ca} x {cb}": a[ca] * b[cb] for ca in a.columns for cb in b.columns}
    return pd.DataFrame(cols, index=a.index)


def interaction_terms(feats: pd.DataFrame, main: dict[str, pd.DataFrame], selected: list[str]) -> dict[str, pd.DataFrame]:
    """Every two-way interaction among the selected main effects.

    `geo` has Canada / Other dummies with very few purchases outside the US, so its
    interactions use a US / non-US indicator instead (the geo main effect spans it).
    """
    partner = dict(main)
    partner["geo"] = pd.DataFrame({US_TERM: (feats["geo"] == "US").astype(float)}, index=feats.index)
    return {f"{a} x {b}": interaction_block(partner[a], partner[b])
            for a, b in combinations(selected, 2)}


def assemble(blocks: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame:
    X = pd.concat([blocks[n] for n in names], axis=1) if names else pd.DataFrame(index=next(iter(blocks.values())).index)
    X.insert(0, "Intercept", 1.0)
    return X


# ---------------------------------------------------------------------------
# Fitting and testing
# ---------------------------------------------------------------------------

def fit_logit(y, X: pd.DataFrame):
    """Maximum-likelihood logistic regression (Newton-Raphson, as in Week 5)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.Logit(y, X).fit(disp=0, maxiter=200)


def deviance_test(small, big) -> dict:
    """Deviance Chi-square test between nested logistic models: 2 * (llf_big - llf_small)."""
    chi2 = 2 * (big.llf - small.llf)
    df = int(big.df_model - small.df_model)
    return {"chi2": chi2, "df": df, "p": stats.chi2.sf(chi2, df) if df > 0 else np.nan}


LOG_COLUMNS = ["step", "term entered", "df", "chi2", "p", "log-likelihood", "Tjur R2"]


def forward_selection(y, blocks: dict[str, pd.DataFrame], candidates: list[str],
                      start: list[str] | None = None, alpha: float = 0.05, verbose: bool = True):
    """Forward Selection by the Deviance Chi-square test (Week 3 algorithm, Week 5-6 logistic version).

    At each step every remaining candidate is added to the current model one at a time; the
    candidate with the smallest p-value enters if p < alpha. Stops at the first step where none
    qualifies, so a run with a smaller alpha is a prefix of a run with a larger alpha.

    A candidate is excluded from the comparison (and recorded) if its fit raises an error, does not
    converge, has a rank-deficient design (an empty or collinear column), or has no finite p-value
    or no added degrees of freedom. Sparse interaction cells are the usual cause.

    Returns (selected term names, step log, final fitted model). The step log has a `skipped`
    DataFrame in `log.attrs["skipped"]` (one row per step and excluded candidate).
    """
    selected = list(start or [])
    remaining = [c for c in candidates if c not in selected]
    current = fit_logit(y, assemble(blocks, selected))
    log, skipped = [], []
    while remaining:
        step = len(selected) + 1
        trials = []
        for c in remaining:
            X = assemble(blocks, selected + [c])
            try:
                m = fit_logit(y, X)
            except Exception as e:                      # e.g. singular matrix, perfect separation
                skipped.append({"step": step, "term": c, "reason": f"fit failed: {type(e).__name__}"})
                continue
            t = deviance_test(current, m)
            if not m.mle_retvals["converged"]:
                reason = "did not converge"
            elif np.linalg.matrix_rank(X.values) < X.shape[1]:
                reason = "rank-deficient design"
            elif t["df"] <= 0 or not np.isfinite(t["p"]):
                reason = "no valid test (df <= 0 or p not finite)"
            else:
                trials.append((c, m, t))
                continue
            skipped.append({"step": step, "term": c, "reason": reason})
        if not trials:
            break
        c, m, t = min(trials, key=lambda r: r[2]["p"])
        if not t["p"] < alpha:
            break
        selected.append(c)
        remaining.remove(c)
        log.append({"step": step, "term entered": c, "df": t["df"], "chi2": t["chi2"],
                    "p": t["p"], "log-likelihood": m.llf, "Tjur R2": tjur(y, m.predict())})
        if verbose:
            print(f"step {step:>2}: + {c:<28} df={t['df']} chi2={t['chi2']:>9.1f} p={t['p']:.2e}")
        current = m
    log_df = pd.DataFrame(log, columns=LOG_COLUMNS)
    skipped_df = pd.DataFrame(skipped, columns=["step", "term", "reason"])
    log_df.attrs["skipped"] = skipped_df
    if verbose and len(skipped_df):
        n = skipped_df["term"].nunique()
        print(f"{n} candidate term(s) were excluded because their fit was invalid (see log.attrs['skipped']).")
    return selected, log_df, current


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def tjur(y, p) -> float:
    """Tjur's coefficient of discrimination: mean predicted p of events minus of non-events (Week 5)."""
    y, p = np.asarray(y), np.asarray(p)
    return p[y == 1].mean() - p[y == 0].mean()


def deviance_residuals(y, p) -> np.ndarray:
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-12, 1 - 1e-12)
    d = -2 * (y * np.log(p) + (1 - y) * np.log(1 - p))
    return np.sign(y - p) * np.sqrt(d)


def pearson_residuals(y, p) -> np.ndarray:
    y, p = np.asarray(y), np.asarray(p)
    return (y - p) / np.sqrt(p * (1 - p))


def model_summary_row(name, model, y, p) -> dict:
    return {"model": name, "parameters": int(model.df_model) + 1 if hasattr(model, "df_model") else np.nan,
            "log-likelihood": model.llf if hasattr(model, "llf") else np.nan,
            "AIC": model.aic if hasattr(model, "aic") else np.nan,
            "Tjur R2": tjur(y, p)}


def confusion(y, p, threshold: float) -> pd.DataFrame:
    """Confusion matrix in the Week 8 layout: rows = observed, columns = predicted, plus sensitivity."""
    y, pred = np.asarray(y), (np.asarray(p) >= threshold).astype(int)
    cm = pd.crosstab(pd.Series(y, name="Abandoned?"), pd.Series(pred, name="Predicted"),
                     dropna=False).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    cm.columns, cm.index = ["No", "Yes"], ["No", "Yes"]
    cm["Sensitivity"] = [cm.loc["No", "No"] / cm.loc["No"].sum(), cm.loc["Yes", "Yes"] / cm.loc["Yes"].sum()]
    return cm


def accuracy(y, p, threshold: float) -> float:
    return float(((np.asarray(p) >= threshold).astype(int) == np.asarray(y)).mean())


def odds_ratio_table(model, alpha: float = 0.05) -> pd.DataFrame:
    """Odds ratios with Wald confidence intervals (exp of coefficient and of its interval)."""
    ci = model.conf_int(alpha)
    t = pd.DataFrame({"coef": model.params, "std err": model.bse, "odds ratio": np.exp(model.params),
                      "OR ci low": np.exp(ci[0]), "OR ci high": np.exp(ci[1]), "p": model.pvalues})
    return t
