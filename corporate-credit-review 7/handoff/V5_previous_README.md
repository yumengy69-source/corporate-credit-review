# Machine Learning Team 1
## Corporate Credit Review Dashboard · UC Berkeley IEOR 242A

An interactive research prototype for allocating limited corporate credit-review capacity. All monetary values are **hypothetical screening values**, not measured savings, profit, lending losses or investment returns. Financial vulnerability is a transparent preference score, not default probability or a credit rating.

### V4 · Visual refinements (built directly on V3)

- Navigation: widened rail, vertically arranged icon and label, no word wrapping; compact mobile rail retained.
- Review Workspace: shared card row with Decision Map tabs inside the left card; stretch alignment and matching minimum heights. Scenario Lab is slightly wider, model labels are compact and unique, and Advanced Risk Settings remain accessible even in Presentation Mode (collapsed by default).
- Company Intelligence: numeric-only Decision Journey, with forecast value retained as a secondary metric, no calculation strings or explanatory paragraphs, warm tan Priority card, and the actual status, rank and capacity retained. Hypothetical value label remains necessary. Outlook legend moved below the chart, with dedicated margins and axis padding for all three value labels.
- Strategy Lab: increased research-button padding and icon separation; extra space between the sensitivity heading and heatmaps; compact pending notice and five individually spaced policy tiles; Key Finding shares the performance row and its note is separately spaced below.
- Verification: 17 tests passed, including compact model labels and Outlook label-space checks across representative and extreme real rows. All 24 original data, handoff and core calculation files are byte-identical to V3. No official policy/evaluation handoff has been added. Streamlit/browser visual and interaction checks remain unexecuted in the authoring environment; verify on your Mac, especially alignment at your screen width.

### V3 · UI/UX redesign (built directly on V2)

- **Navigation:** narrow fixed dark capsule with line icons, short labels and tooltips; Presentation Mode and Reset Demo are in the top header. The traditional Streamlit sidebar and top page bar are removed. At narrow viewport widths the rail moves to the bottom.
- **Review Workspace:** asymmetric four-card CSS grid (two large cards and two stacked small cards), Decision Map and independent right-hand Scenario Lab card; controls update the same policy result. Map / Ranked List tabs preserve full search, filtering, selection and CSV export. A dynamic insight and stacked status distribution show actual portfolio allocation. All 13 model choices remain available with main/baseline/robustness labels.
- **Company Intelligence:** dark company dossier, rank-order previous/next buttons, searchable ID, up to five neighboring company cards and real-data quick exploration. Near cutoff selects the last selected firm only when capacity binds; unavailable case types are disabled. The two branches of the decision journey converge horizontally into priority, net value and final allocation. Financial vulnerability contribution bar and profitability chart sit side by side; detailed ratios/changes and component values are expandable.
- **Strategy Lab:** clickable Prediction / Decision / Sensitivity research cards switch one content region. Prediction defaults to zero-change and the two historical-change forest fits; the feature and target filters apply to this display, and Show All exposes all matching configurations. The highlight follows the minimum displayed error, with ties. Decision mode offers policy/model comparison headings and explicitly pending official results (metric controls disabled until data arrive). Sensitivity retains both live expected-outcome heatmaps; it does not claim to measure historical utility. Methodology and limitations are expandable.
- **Presentation:** hide secondary sections, keep Advanced Risk Settings available as a collapsed expander, enlarge core values and Decision Map; primary controls remain in the workspace. To edit the scenario from another page, return to Review Workspace via the rail. Scenario values and research filters persist across page changes; reset restores the default demo.
- **Chart interactions:** no toolbar, zoom, pan or double-click reset; hover and decision-map point selection retained.
- **Integrity:** all 24 files in data, handoff and the four core computational modules (`data_loader.py`, `decision_engine.py`, `policy_adapter.py`, `evaluation.py`) are byte-for-byte identical to V2. No model retraining or new outcome valuation. 15 automated data/math/chart/presentation-helper tests passed. Streamlit is unavailable in the authoring environment; actual browser interaction and visual QA remain to be performed on the user's Mac.

### 1. Launch on Mac / VS Code

1. Extract the ZIP, open the `corporate-credit-review` folder in VS Code (File → Open Folder), and open Terminal → New Terminal. Make sure `app.py` is in the current directory (`ls`). Python 3.11 or 3.12 is recommended.
2. Run the following in the terminal. Installation requires access to PyPI; no internet connection is required to run the dashboard once installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the Local URL printed by Streamlit (normally `http://localhost:8501`). Stop the server with Ctrl+C. If the port is occupied, use `python -m streamlit run app.py --server.port 8502`. For later launches, activate `.venv` and run the last command again. No model training, API keys, external services or database are required.

### 2. Demo sequence (verified numerical reference; UI not browser-tested here)

The default scenario is the 2018 outcome portfolio, with financial inputs from FY 2016–2017, original-target Random Forest with current ratios and historical changes, 10% capacity, $150 cost, $50 per point, L=10 pp, λ=1, equal weights. This is Benito's validation-selected historical-change main model, not a test-set winner. The outcome year is not a filing date.

| Measure | Baseline ($150 cost) | Higher cost ($600) |
|---|---:|---:|
| Portfolio | 2,336 | 2,336 |
| Annual capacity | 233 | 233 |
| Eligible | 2,272 | 208 |
| Selected | 233 | 208 |
| Unused slots | 0 | 25 |
| Expected net review value | $137,474.40 | $33,566.11 |
| Total review cost | $34,950 | $124,800 |

- In **Review Workspace**, explain the green selected, coral eligible but unselected, and gray ineligible points. Dashed and dotted curves distinguish eligibility and the capacity cutoff. Click a company point to open its profile, or use the Ranked Review List tab and search for `C4157` (baseline rank 1), then open Company Intelligence.
- In **Company Intelligence**, trace the historical financial profile, signed forecast, residual scenarios and training-based vulnerability into priority, net review value and the decision. Scenario values stay shared across pages; edit them in Review Workspace.
- Return to the workspace and raise review cost from $150 to $600. At fixed v and unchanged other parameters the rank order stays the same, but eligible firms and review selections change, leaving 25 unused slots. Use Reset demo to restore the original parameters and top-ranked baseline company. Presentation mode enlarges core values and the map, and hides secondary sections.
- In **Strategy Lab**, compare all 13 real forecast specifications and historical sample groups. Show that zero change has a lower overall MAE than the main forest; distinguish prediction accuracy from the still-pending official downstream policy evaluation. Switch to the Sensitivity research card for both prospective heatmaps; they use the current provisional policy, not realized outcomes.

The $600 scenario is a deliberately high-cost demo, not the proposed baseline. Its use is solely illustrative. The CSV reference files are `data/audit/provisional_demo_summary.csv` and `provisional_selected_cost_{150,600}.csv`.

### 3. Data provenance and semantics

All dashboard records are copied from the two December 5–6 handoff ZIPs without generating mock companies. The project includes the prepared financial contexts, full forecasts and residuals, validation locks, metric files, and held-out outcomes. Original raw accounting data and model-training scripts remain in the original handoff ZIPs; they are not needed for this app. See `handoff/` for the original data dictionary, START_HERE notes, source/license metadata, forecast report notes and data pipeline verification summary.

| Source | Project path | Usage |
|---|---|---|
| Camellia | `data/decision/financial_context_{train,validation,test}.csv` | Raw ratio levels, prior-year changes, fixed training-based vulnerability percentiles; training and validation contexts also support QA |
| Benito | `data/predictions/predictions.csv` | 13 configurations × 2,815 forecast rows |
| Benito | `data/predictions/validation_residuals.csv` | 13 configurations × 233 validation residuals |
| Benito | `data/predictions/model_selection.csv`, `validation_grid.csv`, `test_errors.csv` | Locked settings, validation and test accuracy |
| Camellia | `data/evaluation/y_test.csv` | Actual test outcomes, isolated from policy; used only in historical forecast accuracy verification |

Join on `company_id, feature_year, target_year`, not row order. Filter all three specification columns (`model`, `feature_set`, `training_target`) to obtain matching test forecasts and validation residuals. The selected year is target_year (2016, 2017, 2018; 193, 286 and 2,336 firms). There are 3,142 training and 233 validation firms, all disjoint. Each anonymized company has one observation. Never interpret company IDs as verified names or SEC identifiers.

Financial context ratios are unscaled; multiply percentage ratios and their changes by 100 for display. Current ratio and asset turnover remain multiples. Forecasts and outcomes are already pp. The prior-year profitability level is `100*(profitability_t - profitability_delta)`; the forecasted next-year level is `100*profitability_t + predicted_profitability_change_pp`. No actual target-year financial outcome is shown in Company Intelligence.

### 4. Mathematical policy

`src/decision_engine.py` implements the **provisional** decision engine from the final proposal and work plan:

- F = sum of the four training-reference percentiles weighted by normalized nonnegative weights. An all-zero input is rejected; the UI restores equal weights if that condition occurs.
- E[D] = mean across all 233 same-specification residual scenarios of `clip(-(forecast + residual), 0, L)`.
- P = (1 + λF) E[D]; V = vP − c.
- Sort P descending (equivalent to V descending for common positive v and common c), tie-break by ascending original Company ID string. Select only V > 0 and rank ≤ K. This optimizes the sum of selected V under equal per-firm capacity consumption; unused slots allowed.
- **Provisional choices pending Daniel:** `K = floor(N × capacity_pct / 100)`; tie-break uses lexicographic Company ID; comparison is strict `V > 0` without rounding; use unrounded scores for all calculations. The UI displays rounded values only.
- The eligibility boundary is c/[v(1+λF)] in expected deterioration units. If eligible count exceeds K>0, the cutoff is the lowest selected P/(1+λF); zero capacity has no selected-company cutoff. Colors reflect the actual selected flags rather than visual position, especially at ties.

### 5. Handoff integration

**Daniel:** When `policy.py` arrives, keep this original implementation as the reference until the official implementation is compared. Place the official code under `src/` (or use its required import structure). Edit only `src/policy_adapter.py::run_policy` to call Daniel's actual function with the appropriate mapping. Do not assume its signature before reading the file. All decision-based views use this adapter, including sensitivity and ranking. The adapter contract is:

```python
run_policy(frame, residuals, scenario) -> pandas.DataFrame
```

`frame`: a single target-year portfolio, contains the three keys, original ratio levels/changes, four fixed vulnerability components, and `predicted_profitability_change_pp`; no actual outcomes. `residuals`: a one-dimensional array of 233 same-model validation errors. `scenario`: immutable dataclass with capacity_pct, cost, value, cap, lam, and weights in leverage/liquidity/current profitability/retained earnings order. Return all original fields plus `F`, `expected_deterioration`, `priority`, `net_value`, `rank`, `eligible`, `selected`, `status`, sorted in descending priority with official tie handling. Rank is one-based; eligible/selected are booleans. Status strings match `SELECTED`, `ELIGIBLE`, `INELIGIBLE` in `decision_engine.py`.

If Daniel's K convention differs, update the common `capacity()` helper and `summary()` and the UI caption; map cutoff, company decision explanations and tests must use the official rule. Verify the TA example and the official reference scenario before replacing `POLICY_STATUS`. Clear Streamlit's cache/restart after modifying the adapter.

**Jiarui (Jerry):** `Policy Battle` intentionally shows Pending until the official held-out evaluation is delivered. Keep official tables under `data/evaluation/`; preserve year, model specification, policy name, count, weights, capacity, cost, value, cap, seed or number of random draws, metric definitions, and reference scenario metadata. Update `views/strategy_lab.py` to read those actual files. Do not pass actual outcomes to `run_policy`. Compare combined, forecast-only, F-only, leverage-first and repeated random strategies at matched review counts within each year; separately report optional/full capacity/no review. Use the same actual-deterioration and valuation definitions across policies. Any static tables must have labels indicating their own scenario, not the active workspace scenario. Replace prospective sensitivity charts with official historical results if supplied, or retain both with distinct labels. Never present expected and realized hypothetical utility as the same measure.

### 6. Validation and status

```bash
python -m pytest -q
python -m compileall -q app.py src views tests
```

The recorded test result is in `tests/RESULTS.txt`. The tests also verify fixed-axis chart settings, modebar configuration, real-data case exploration, dynamic insight, prediction filters and presentation map size. The tests check all 13 forecast configurations and matching keys/residuals, recompute every fixed vulnerability percentile against training data, verify all 104 historical metric rows from observed outcomes, check the TA example against exhaustive small-case allocation, enforce strict eligibility and tie rules, test zero capacity/zero cap and custom weights, confirm cost/value rank invariance, exercise all 39 model/year combinations in three scenarios, validate the reference demo, and serialize Plotly charts and sensitivity results.

**Completed:** data integration, all three Streamlit page implementations, shared scenario controls, decision map, KPIs, list/search/filter/CSV export, company profile/outlook/journey, forecast comparison, prospective sensitivity, reset and lightweight presentation mode.

**Pending:** official policy adapter replacement and official historical policy evaluation, official reference scenario comparison. No Jerry results are fabricated. No official Policy Battle metrics are claimed.

**Environment limitation:** Streamlit was not installed in the authoring runtime and PyPI could not be reached (DNS/network failure). Python compilation, data/mathematical tests and Plotly figure serialization were executed; Streamlit server startup, browser interaction, presentation visual QA, and installation in a fresh Mac environment were not executed. The stylesheet implements the described warm neutral/Morandi glass-card visual direction; a UI reference image was not included in the current upload batch, so there is no verified pixel match. Before presentation, use the checklist below and save fallback screenshots locally.

| Manual browser checklist | Expected result |
|---|---|
| Launch | All three fixed-rail buttons navigate; no error banner |
| Change year/model | Portfolio counts update; 13 options; no mismatched residuals |
| Move cost to 600 in baseline | 208 selected, 25 unused; list and map agree |
| Capacity zero | No selected points, zero total expected utility, no cutoff |
| Click a firm in map | Company Intelligence shows same ID, rank and scenario |
| Select via list and return | Correct firm opens; all scenario controls remain unchanged |
| Change vulnerability weights, cap, λ | F / E[D] / rank update as relevant; all-zero weights reset |
| Strategy Lab | Exact historic forecast metrics; Policy Battle pending; select the Sensitivity card to test live heatmaps |
| Toggle presentation and Reset demo | Presentation mode enlarges the map; reset restores baseline / C4157 |
| Chart interaction | No Plotly toolbar, no wheel/drag zoom or double-click reset; hover and point selection still work |
| Map/list tabs | Switching tabs does not require scrolling to a second full-page section |
| Export | CSV contains only selected firms and no actual future outcomes |

### 7. Project layout

```text
app.py                     Streamlit entry point / page routing
src/data_loader.py          File schemas, validation, matching
src/decision_engine.py      Pure NumPy/Pandas provisional policy
src/policy_adapter.py       Official-policy integration seam
src/evaluation.py           Prospective sensitivity calculation
src/scenario_state.py       Shared controls and reset
src/charts.py               Plotly figure builders
src/ui_helpers.py           Pure display selectors and explanatory text
views/                      Three page implementations
assets/styles.css           Warm neutral glass-card design system
.streamlit/config.toml      Streamlit theme
handoff/                    Original documentation and provenance
 data/                      Prepared real data and provisional references
 tests/                     Unit/integration tests and execution record
```

AI assistance: ChatGPT assisted in implementing the dashboard, provisional policy, tests and documentation. Team members should review the implementation, run the UI and verify final official results before submission. The forecast and financial preprocessing are the delivered team outputs, not newly trained models.
