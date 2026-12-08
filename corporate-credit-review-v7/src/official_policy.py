"""Capacity-constrained financial review policy."""

import numpy as np
import pandas as pd


def calculate_expected_deterioration(
    predictions, residuals, deterioration_cap=10.0
):
    """Estimate capped deterioration using validation residuals."""

    predictions = np.asarray(predictions, dtype=float).ravel()
    residuals = np.asarray(residuals, dtype=float).ravel()

    if residuals.size == 0:
        raise ValueError("Residuals cannot be empty.")

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions must be finite.")

    if not np.isfinite(residuals).all():
        raise ValueError("Residuals must be finite.")

    if not np.isfinite(deterioration_cap) or deterioration_cap < 0:
        raise ValueError("Invalid deterioration cap.")

    scenarios = predictions[:, None] + residuals[None, :]

    deterioration = np.clip(
        -scenarios, 0, deterioration_cap
    )

    return deterioration.mean(axis=1)


def calculate_priority(
    expected_deterioration,
    vulnerability,
    vulnerability_weight=1.0
):
    """Calculate vulnerability-adjusted priority."""

    d = np.asarray(expected_deterioration, dtype=float).ravel()
    f = np.asarray(vulnerability, dtype=float).ravel()

    if d.shape != f.shape:
        raise ValueError("Input lengths must match.")

    if not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Invalid deterioration values.")

    if not np.isfinite(f).all() or ((f < 0) | (f > 1)).any():
        raise ValueError("Vulnerability must be between 0 and 1.")

    if not np.isfinite(vulnerability_weight) or vulnerability_weight < 0:
        raise ValueError("Invalid vulnerability weight.")

    return d * (1 + vulnerability_weight * f)


def optimize_reviews(
    data,
    value_per_point=50,
    review_cost=150,
    capacity=20
):
    """Select the highest positive net values for one year."""

    if not isinstance(capacity, (int, np.integer)) or capacity < 0:
        raise ValueError("Capacity must be a nonnegative integer.")

    if not np.isfinite(value_per_point) or value_per_point < 0:
        raise ValueError("Invalid value per point.")

    if not np.isfinite(review_cost) or review_cost < 0:
        raise ValueError("Invalid review cost.")

    if "target_year" in data and data["target_year"].nunique() > 1:
        raise ValueError("Optimize one target year at a time.")

    ranked = data.copy()

    if not np.isfinite(ranked["priority_score"]).all():
        raise ValueError("Priority scores must be finite.")

    ranked["net_value"] = (
        value_per_point * ranked["priority_score"]
        - review_cost
    )

    ranked = ranked.sort_values(
        ["net_value", "company_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    ranked["rank"] = np.arange(1, len(ranked) + 1)

    ranked["eligible"] = ranked["net_value"] > 0

    ranked["selected"] = (
        ranked["eligible"]
        & (ranked["rank"] <= capacity)
    )

    return ranked


def run_policy(
    data,
    residuals,
    capacity=20,
    value_per_point=50,
    review_cost=150,
    vulnerability_weight=1.0,
    deterioration_cap=10.0
):
    """Run the complete decision policy separately by year."""

    scored = data.copy()

    scored["expected_deterioration_pp"] = (
        calculate_expected_deterioration(
            scored["predicted_profitability_change_pp"],
            residuals,
            deterioration_cap
        )
    )

    scored["priority_score"] = calculate_priority(
        scored["expected_deterioration_pp"],
        scored["F_equal_weight"],
        vulnerability_weight
    )

    if scored.empty:
        return optimize_reviews(
            scored, value_per_point, review_cost, capacity
        )

    if scored["target_year"].isna().any():
        raise ValueError("Target years cannot be missing.")

    annual_results = []

    for year, group in scored.groupby("target_year"):

        annual_results.append(
            optimize_reviews(
                group,
                value_per_point,
                review_cost,
                capacity
            )
        )

    return pd.concat(annual_results, ignore_index=True)
