# Machine Learning Team 1 · Corporate Credit Review Dashboard V6
UC Berkeley IEOR 242A. Final team handoff integration, built on V5 layout.

## Run (Mac / VS Code)
Extract the ZIP, open the `corporate-credit-review` folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
If you already have the V5 environment, activate it and run the last command from the new project folder. No retraining, API keys or external data needed. Use `python -m pytest -q tests/test_dashboard.py` for verification.

## What changed
- V5 visual style and layout retained. Company search, previous/next, decision map selection, ranked list and CSV export retained. Hypothetical value label restored in company header.
- Daniel's supplied `policy.py` is preserved unmodified at `src/official_policy.py`. `src/policy_adapter.py` calls it for the chosen outcome year and model with the original validation residuals. The adapter passes the active weighted vulnerability as `F_equal_weight` on a temporary copy, restores the original equal-weight field, and maps output column names to existing UI fields. Annual capacity is floored as in Jiarui's reference. The old pure calculation functions remain for regression tests; they are not the active allocation policy.
- Seven overlapping financial, forecast and outcome CSV files match the final handoff byte for byte. The existing 13 forecasting specifications and inputs are retained. Actual outcomes are never passed into live allocation.
- Strategy Lab: Prediction remains Benito's locked experiment; Decision uses Jiarui's official all-model yearly and pooled exports, with five matched-count policies, all 13 specifications, five metrics (including capture rate), and separate optional/full/no review comparison. Historical reference settings are fixed, not linked to the live scenario. Random is the supplied 500-draw mean per year. Sensitivity has two distinct sources: exported historical scenarios (102, six analysis dimensions) and the original live expected-outcome heatmaps. Historical controls filter precomputed results, not arbitrary backtests.
- Source tables are in `data/evaluation/official/`; formal notebooks, policy examples, and handoff notes are in `handoff/final/`. The notebooks are provenance artifacts, not dashboard runtime dependencies; their original Colab paths require adaptation to reproduce the entire analysis. Earlier README is archived in `handoff/V5_previous_README.md` for history only.

## Verified reference (2018)
Main random forest, capacity 10% (233 slots / 2,336 firms), $150 cost, $50/point, lambda 1, cap 10 pp, equal weights. The 233 selected company IDs and their order match Jiarui's reference; expected net value $137,474.40, realized hypothetical utility $44,758.92, capped deterioration capture 21.71%. At cost $600 the live policy selects 208 firms, leaving 25 slots.

Daniel sorts by net value and then company ID. Mathematically equal/near-equal scores can reorder at machine precision when value/cost change; the original exact rank-invariance test was replaced with numerical score-order equivalence and separate official reference checks. No changes to Daniel's source. Displayed rounded ranks/values do not change optimization calculations.

## Presentation findings
At the pooled reference 280 reviews, combined captures 20.03% of capped deterioration vs forecast-only 19.65%, vulnerability-only 14.45%, leverage-first 12.75%, random 9.94%. Hit rate is similar to random (46.79% vs 46.14%), while captured severity per review is higher. Zero change has lower overall forecast MAE than the forests, yet lower combined-policy capture. The clipped forest has higher capture with forecast-only (22.23%) than combined (20.88%). These are descriptive held-out results, not evidence that test-selected settings generalize.

## Validation and limitations
19 automated tests passed (including official reference selection/order, realized utility recomputation and exported historical table coverage); Python compile check passed. Streamlit is not available in the authoring runtime, so browser visual and interaction testing remain outstanding. Please run the three pages on your Mac before presentation. Dollar amounts are hypothetical screening utility, not observed profit, savings or avoided credit loss. Vulnerability is not default probability. Test portfolio is historical and dominated by 2018; residual transfer and missing filing dates remain limitations.

## V7 — Strategy Lab simplification

The Review Workspace and Company Intelligence views are unchanged. Strategy Lab now has two main research modes, with only sample and error measure visible by default in Prediction. Advanced forecast filters retain all 13 configurations. Decision defaults to three headline metrics; raw and capped totals remain in the detailed evaluation table. The paired horizontal-bar chart uses the locked all-test-years MAE and Combined Score capture rate for the three focal models (280 matched reviews each), with independent axes. It is a fixed historical comparison, not a live scenario result. Robustness & Methodology retains the exported historical sensitivity analysis and limitations, including the original six sensitivity dimensions and exact results. The redundant live sensitivity heatmaps are removed from the UI only. All existing data files and official policy code are unchanged. CSS additions are scoped to Strategy Lab. The original Streamlit installation instructions remain applicable.

Validation: 21 automated tests passed, including source-value and chart trace checks for the paired comparison and sensitivity findings. Python source compilation passed. Browser rendering and pixel-level alignment were not tested in this environment (Streamlit is not installed).
