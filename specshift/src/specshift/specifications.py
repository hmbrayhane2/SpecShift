"""Specification objects and one-at-a-time generation of variants."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .exceptions import InvalidConfigurationError
from .utils import as_list, check_period

FUNCTIONAL_FORMS = ("linear", "log", "sqrt", "asinh", "quadratic")
COV_TYPES = ("nonrobust", "HC0", "HC1", "HC2", "HC3")
VARIATION_KEYS = (
    "add_control", "remove_control", "sample_period", "sample_filter",
    "outlier_threshold", "functional_form", "cov_type",
)


@dataclass(frozen=True)
class Specification:
    """A fully described regression specification."""

    spec_id: str
    description: str
    category: str
    changes: Mapping[str, Any]
    controls: tuple[str, ...]
    period: tuple[float, float] | None = None
    queries: tuple[str, ...] = ()
    outlier_threshold: float | None = None
    functional_form: str = "linear"
    cov_type: str = "nonrobust"


def generate_variants(
    baseline: Specification, variations: Mapping[str, Any], outcome: str, target: str
) -> list[Specification]:
    """Create one specification per requested alternative (never combinations)."""
    if not isinstance(variations, Mapping):
        raise InvalidConfigurationError("variations must be a dictionary.")
    unknown = set(variations) - set(VARIATION_KEYS)
    if unknown:
        raise InvalidConfigurationError(
            f"Unknown variation(s) {sorted(unknown)}. Allowed: {list(VARIATION_KEYS)}"
        )

    variants: list[Specification] = []

    def add(category: str, description: str, changes: dict, **fields: Any) -> None:
        variants.append(replace(
            baseline, spec_id=f"S{len(variants) + 1:02d}", category=category,
            description=description, changes=changes, **fields,
        ))

    def alternatives(key: str) -> list:
        values = as_list(variations.get(key))
        if any(value in values[:i] for i, value in enumerate(values)):
            raise InvalidConfigurationError(f"{key} lists the same alternative twice: {values}")
        return values

    for name in alternatives("add_control"):
        if name in (outcome, target) or name in baseline.controls:
            raise InvalidConfigurationError(
                f"Cannot add {name!r}: it is already the outcome, target or a baseline control."
            )
        add("Added control", f"Add {name}", {"add_control": name},
            controls=(*baseline.controls, name))

    for name in alternatives("remove_control"):
        if name not in baseline.controls:
            raise InvalidConfigurationError(f"Cannot remove {name!r}: not a baseline control.")
        add("Removed control", f"Remove {name}", {"remove_control": name},
            controls=tuple(c for c in baseline.controls if c != name))

    periods = variations.get("sample_period")
    # Accept a single (start, end) tuple as well as a list or tuple of them.
    if isinstance(periods, tuple) and not any(isinstance(p, (tuple, list)) for p in periods):
        periods = [periods]
    checked = [check_period(p) for p in as_list(periods)]
    if len(set(checked)) != len(checked):
        raise InvalidConfigurationError("sample_period lists the same period twice.")
    for start, end in checked:
        add("Sample period", f"Period {start} to {end}", {"sample_period": [start, end]},
            period=(start, end))

    filters = variations.get("sample_filter") or {}
    if not isinstance(filters, Mapping):
        raise InvalidConfigurationError("sample_filter must be a {label: query} dictionary.")
    for label, query in filters.items():
        add("Sample inclusion", f"Include only: {label}", {"sample_filter": query},
            queries=(*baseline.queries, query))

    for threshold in alternatives("outlier_threshold"):
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.number))
                or not np.isfinite(threshold) or threshold <= 0):
            raise InvalidConfigurationError(
                f"outlier_threshold must be a positive number, got {threshold!r}."
            )
        add("Outlier treatment", f"Exclude |z| > {threshold:g}",
            {"outlier_threshold": float(threshold)}, outlier_threshold=float(threshold))

    for form in alternatives("functional_form"):
        if form not in FUNCTIONAL_FORMS[1:]:
            raise InvalidConfigurationError(
                f"functional_form must be one of {FUNCTIONAL_FORMS[1:]}, got {form!r}."
            )
        add("Functional form", f"{form} form of {target}", {"functional_form": form},
            functional_form=form)

    for cov_type in alternatives("cov_type"):
        if cov_type not in COV_TYPES:
            raise InvalidConfigurationError(f"cov_type must be one of {COV_TYPES}.")
        if cov_type == baseline.cov_type:
            raise InvalidConfigurationError(f"cov_type {cov_type!r} is already the baseline.")
        add("Standard errors", f"{cov_type} standard errors", {"cov_type": cov_type},
            cov_type=cov_type)

    return variants
