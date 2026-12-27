"""Variant-versus-baseline metrics and ranking by decision category."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .regression import SpecResult


def coefficient_difference(baseline: float, variant: float) -> float:
    """``variant - baseline``."""
    return variant - baseline


def percentage_change(baseline: float, variant: float, zero_tolerance: float = 1e-8) -> float:
    """``100 * (variant - baseline) / |baseline|``; NaN if the baseline is near zero."""
    if abs(baseline) <= zero_tolerance:
        return np.nan
    return 100.0 * (variant - baseline) / abs(baseline)


def sign_reversed(baseline: float, variant: float) -> bool:
    """True only for strictly opposite signs."""
    return bool(np.sign(baseline) * np.sign(variant) < 0)


def significance_change(baseline_p: float, variant_p: float, alpha: float) -> str:
    """One of ``"lost"``, ``"gained"`` or ``"unchanged"`` (significant means p < alpha)."""
    before, after = baseline_p < alpha, variant_p < alpha
    if before == after:
        return "unchanged"
    return "lost" if before else "gained"


def intervals_overlap(a_low: float, a_high: float, b_low: float, b_high: float) -> bool:
    """Whether two closed intervals intersect. Not a test of coefficient equality."""
    return bool(a_low <= b_high and b_low <= a_high)


def compare(
    baseline: SpecResult, variant: SpecResult, alpha: float, zero_tolerance: float
) -> dict:
    """All sensitivity metrics for a successfully estimated variant."""
    delta = coefficient_difference(baseline.effect, variant.effect)
    se_delta = variant.std_error - baseline.std_error
    return {
        "delta": delta,
        "abs_delta": abs(delta),
        "percentage_change": percentage_change(baseline.effect, variant.effect, zero_tolerance),
        "delta_in_baseline_se": delta / baseline.std_error,
        "sign_reversal": sign_reversed(baseline.effect, variant.effect),
        "significance_change": significance_change(baseline.p_value, variant.p_value, alpha),
        "ci_overlap": intervals_overlap(
            baseline.ci_low, baseline.ci_high, variant.ci_low, variant.ci_high),
        "se_change": se_delta,
        "se_pct_change": 100.0 * se_delta / baseline.std_error,
        "r_squared_change": variant.r_squared - baseline.r_squared,
    }


def rank_decisions(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Rank decision categories by their largest absolute change from baseline.

    Descriptive only: it is conditional on the alternatives that were tested.
    """
    columns = ["rank", "category", "largest_change_spec", "description", "effect", "delta",
               "max_abs_delta", "median_abs_delta", "n_tested", "n_succeeded"]
    rows = []
    for category, group in comparisons.groupby("category", sort=False):
        succeeded = group[group["status"] == "ok"]
        if succeeded.empty:
            continue
        top = succeeded.loc[succeeded["abs_delta"].astype(float).idxmax()]
        rows.append({
            "category": category, "largest_change_spec": top["spec_id"],
            "description": top["description"], "effect": top["effect"], "delta": top["delta"],
            "max_abs_delta": top["abs_delta"],
            "median_abs_delta": float(succeeded["abs_delta"].median()),
            "n_tested": len(group), "n_succeeded": len(succeeded),
        })
    ranking = pd.DataFrame(rows, columns=columns[1:])
    ranking = ranking.sort_values("max_abs_delta", ascending=False, kind="stable", ignore_index=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return ranking
