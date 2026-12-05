# Interpretation, recommendations and report plan

Source of every number: `notebooks/05_interpretation.ipynb` and the CSVs/figures in `outputs/interpretation/`. Model: Model 1 (main effects, Forward Selection), the model `04_modeling.ipynb` recommends for the story. Test AUC 0.775, Tjur R² 0.152. Models 2 and 3 are practically tied, so none of the conclusions below depend on this choice (Section 6 of the notebook: the largest difference in scenario probability is 2.0 pp, from the qty_bin 6+ level).

## 1. Findings

**Geography is the dominant driver.** SHAP gives it 47% of total importance, more than the next four features combined (`fig17_shap_importance.png`). Outside the US and Canada the odds of abandonment are about 10x the US odds (OR 9.98, CI 8.78–11.35); Canada is 4.2x. If every session were a US session the average abandonment probability would be 0.74, against 0.96 for "Other". Caution: this is a mix of real behaviour and the store's market (a US merchandise store, USD prices, US shipping), so it is a targeting variable, not a lever.

**Returning visitors rarely abandon.** Odds are 0.61x on a second visit and 0.58x from the third, relative to a first visit (−7 to −8 pp). First-visit sessions have the highest abandonment (0.83).

**Larger baskets abandon less.** Compared with a single unit, 2–5 units have odds 0.54x (−9 pp) and 6+ units 0.42x (−13 pp). Shoppers who add several units look like committed (often bulk) buyers.

**Mobile and tablet abandon more.** Mobile OR 1.83 (+7.6 pp vs desktop), tablet OR 1.41 (+4.6 pp).

**Channel matters, with a caveat.** Versus Organic Search: Referral 0.65x, Direct 0.86x, Social 1.79x, Display 1.28x, Paid Search no different. Affiliates is 5.8x but rests on 7 train purchases (CI 2.7–12.3), so quote it as "very high, uncertain".

**Timing and price are small.** Sessions at 0–5 h Pacific are 1.39x the morning odds; December sessions are 0.73x (only one December in the data). Doubling the unit price lowers the odds by about 6%, and each extra log-unit of product views raises them by 15%, which are both under 2 pp on the probability scale.

**SHAP vs coefficients.** The rankings agree on the top and bottom (Spearman rank correlation 0.82; geo first, hour/views/December low). Two differences are informative: `channel` ranks 2nd by largest coefficient but 3rd by SHAP because the extreme levels (Affiliates, Social) are rare, and `visit_bin` ranks 5th by coefficient but 2nd by SHAP because the first-visit/returning split touches many sessions.

## 2. Where the purchases are (test split, decile lift)

Sessions were scored at the first add-to-cart and split into ten equal groups (`fig19_decile_lift.png`, `decile_lift_test.csv`). The 4 lowest-risk deciles hold 73% of all purchases; the top 3 deciles (almost all non-US) hold 2.5%. The calibration is close (predicted vs observed within about 3 pp in every decile). Deciles 4–7 are the "persuadable middle": predicted abandonment 0.73–0.90, mostly US, first-time visitors adding a single unit, with a growing mobile share (2% in decile 4 to 56% in decile 7).

## 3. Recommendations

Findings are associations from observational data, not causal effects. Each recommendation should be run as an A/B test before it is scaled.

1. **Aim cart-recovery effort at US first-visit sessions that added one unit, with mobile first.** This is the group that abandons a lot (≈0.83 for first visits, 0.86 on mobile) but still buys, and it is where the model puts deciles 4–7. Test an exit-intent or reminder prompt for this segment.
2. **Fix the mobile and tablet checkout experience.** The +7.6 pp mobile gap holds with geography, channel, quantity and visit number controlled. Audit mobile checkout steps and test a shorter flow.
3. **Do not spend retention budget on non-US high-risk sessions.** Deciles 8–10 (predicted abandonment ≥0.96) produce 2.5% of purchases. Treat them as a market or shipping question, not a cart-recovery one.
4. **Encourage multi-unit baskets.** Bundles and "add a second item" prompts target the 1-unit segment (abandonment 0.82 vs 0.68 for 6+). Caveat: shoppers who add several units may already be more committed, so the effect of the prompt itself needs a test.
5. **Convert first visits into return visits.** Returning visitors abandon ≈7 pp less. Email capture on first visit with an abandoned-cart email is the natural test.
6. **Use channel for budget, not for onboarding.** Referral traffic converts best; Social and Display are weaker. Re-check Affiliates with more data before acting on it.
7. **Low priority:** time of day, weekend, price. Effects are under 2 pp each.

## 4. Caveats (put on a slide)

- Sessions of the same visitor are not independent (39,808 visitors, 50,087 sessions), so p-values and CIs are somewhat too narrow; effect sizes are the focus.
- Associations, not causes. Geography, channel and device are partly confounded with who the shopper is.
- Single store, a one-year GA sample (Aug 2016–Aug 2017), one December only. The GA `channelGrouping` field disagrees with source/medium for 43% of sessions (see the data dictionary).
- The model predicts at the first add-to-cart and uses nothing that happens later. Optional history features (`prior_purchases`, `prior_atc_sessions`) are unused.
- Accuracy alone is misleading with 80% abandonment (the "always abandoned" baseline is 80% accurate); report Tjur R², AUC, log loss and calibration (see `04_modeling.ipynb`).

## 5. Report and slide outline (PM)

| # | Section | Owner | Source |
|---|---|---|---|
| 1 | Problem, data, label | Teresa Wang | README, `DATA_DICTIONARY.md` |
| 2 | Data overview and EDA | Travis Cui | `02_eda.ipynb`, `outputs/eda/` |
| 3 | Features and leakage checks | Tianrun Liao | `FEATURES.md`, `03_features.ipynb` |
| 4 | Models and evaluation | Zijin Wu | `04_modeling.ipynb`, `outputs/modeling/` |
| 5 | Interpretation (SHAP, odds ratios) | Kevin Huang | `05_interpretation.ipynb`, `outputs/interpretation/` |
| 6 | Recommendations and caveats | Kevin Huang | Sections 3–4 above |

**Consistency checks before submitting:** all models use `sessions_labeled_v3.parquet` with the fixed visitor-level split; the test split was used once for evaluation (and for scoring in the notebook 05 decile table); the performance table in the report matches the `04_modeling.ipynb` summary (the notebook also writes `outputs/modeling/test_performance.csv` when run); every figure cited has a file in `outputs/`.
