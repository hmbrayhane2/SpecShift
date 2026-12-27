"""Transparent rules that label the stability of a conclusion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .exceptions import InvalidConfigurationError

SIGN_SENSITIVE = "Sign-sensitive"
HIGHLY_SENSITIVE = "Highly sensitive"
DIRECTIONALLY_STABLE = "Directionally stable"
STABLE = "Stable"
NOT_ASSESSED = "Not assessed"


@dataclass(frozen=True)
class Thresholds:
    """``alpha``: significance level. ``magnitude``: relative change treated as substantial."""

    alpha: float = 0.05
    magnitude: float = 0.5
    zero_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        if not 0 < self.alpha < 1:
            raise InvalidConfigurationError("alpha must be between 0 and 1.")
        if not self.magnitude > 0:
            raise InvalidConfigurationError("magnitude_threshold must be positive.")
        if not self.zero_tolerance >= 0:
            raise InvalidConfigurationError("zero_tolerance must be non-negative.")


@dataclass(frozen=True)
class Classification:
    """A headline label plus every flag behind it."""

    label: str
    sign_reversal_specs: tuple[str, ...]
    significance_change_specs: tuple[str, ...]
    large_change_specs: tuple[str, ...]
    failed_specs: tuple[str, ...]
    n_succeeded: int
    max_abs_percentage_change: float
    explanation: str


def classify(
    baseline_effect: float, baseline_p: float, comparisons: pd.DataFrame, thresholds: Thresholds
) -> Classification:
    """Apply, in order of precedence: sign, magnitude, significance, stable."""
    ok = comparisons[comparisons["status"] == "ok"]
    failed = tuple(comparisons.loc[comparisons["status"] != "ok", "spec_id"])
    reversed_ = tuple(ok.loc[ok["sign_reversal"] == True, "spec_id"])  # noqa: E712
    changed = tuple(ok.loc[ok["significance_change"] != "unchanged", "spec_id"])
    magnitude_assessable = abs(baseline_effect) > thresholds.zero_tolerance
    large: tuple[str, ...] = ()
    max_pct = np.nan
    if magnitude_assessable and len(ok):
        pct = ok["percentage_change"].astype(float).abs()
        large = tuple(ok.loc[pct > 100 * thresholds.magnitude, "spec_id"])
        max_pct = float(pct.max())

    if ok.empty:
        label, why = NOT_ASSESSED, "No alternative specification was successfully estimated."
    elif reversed_:
        label = SIGN_SENSITIVE
        why = f"The estimate changes sign in {', '.join(reversed_)}."
    elif large:
        label = HIGHLY_SENSITIVE
        why = (f"The estimate differs from baseline by more than {thresholds.magnitude:.0%} "
               f"in {', '.join(large)}.")
    elif changed:
        label = DIRECTIONALLY_STABLE
        why = (f"No sign reversal, but significance at alpha={thresholds.alpha:g} changes "
               f"in {', '.join(changed)}.")
    else:
        label = STABLE
        status = "significant" if baseline_p < thresholds.alpha else "not significant"
        why = (f"No sign reversal and the estimate is {status} at alpha={thresholds.alpha:g} "
               "in the baseline and every estimated alternative.")
    if not magnitude_assessable:
        why += " The baseline is near zero, so relative magnitude was not assessed."
    if large and not baseline_p < thresholds.alpha:
        why += (" The baseline is not significant, so large relative changes may reflect a "
                "baseline close to zero rather than large absolute changes.")
    if failed:
        why += f" {len(failed)} specification(s) failed and are not covered: {', '.join(failed)}."

    return Classification(label, reversed_, changed, large, failed, len(ok), max_pct, why)
