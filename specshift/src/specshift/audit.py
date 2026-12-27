"""Public API: ``SpecificationAudit`` and ``AuditResults``."""
from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import reporting, visualization
from .classification import Classification, Thresholds, classify
from .exceptions import (
    DataError, InvalidColumnError, InvalidConfigurationError, RegressionError,
)
from .regression import SpecResult, build_sample, fit_specification
from .sensitivity import compare, rank_decisions
from .specifications import COV_TYPES, Specification, generate_variants
from .utils import as_list, check_period, data_fingerprint, require_numeric


class SpecificationAudit:
    """One-decision-at-a-time audit of an OLS coefficient.

    Parameters
    ----------
    data : DataFrame. A copy is taken.
    outcome, target : dependent variable and explanatory variable of interest.
    controls : baseline control variables.
    time_column : column used for sample periods (default ``"Year"``).
    sample_period : inclusive ``(start, end)`` for the baseline.
    sample_query : ``DataFrame.eval`` rule applied to every specification.
    cov_type : ``"nonrobust"`` or ``"HC0"`` to ``"HC3"``.
    missing : ``"raise"`` (default) or ``"drop"`` (complete cases per specification).
    outlier_columns : columns screened by the z-score rule (default outcome and target).
    alpha, magnitude_threshold, zero_tolerance : classification settings.
    """

    def __init__(
        self, data: pd.DataFrame, outcome: str, target: str,
        controls: Sequence[str] | None = None, *, time_column: str = "Year",
        sample_period: tuple | None = None, sample_query: str | None = None,
        cov_type: str = "nonrobust", add_intercept: bool = True, missing: str = "raise",
        outlier_columns: Sequence[str] | None = None, alpha: float = 0.05,
        magnitude_threshold: float = 0.5, zero_tolerance: float = 1e-8,
    ) -> None:
        if not isinstance(data, pd.DataFrame) or data.empty:
            raise DataError("data must be a non-empty pandas DataFrame.")
        if data.columns.duplicated().any():
            raise InvalidColumnError("data has duplicated column names.")
        if missing not in ("raise", "drop"):
            raise InvalidConfigurationError('missing must be "raise" or "drop".')
        if cov_type not in COV_TYPES:
            raise InvalidConfigurationError(f"cov_type must be one of {COV_TYPES}.")

        self.data = data.reset_index(drop=True).copy()
        self.outcome, self.target = outcome, target
        self.controls = tuple(as_list(controls))
        variables = [outcome, target, *self.controls]
        if len(set(variables)) != len(variables):
            raise InvalidConfigurationError("Outcome, target and controls must all be different.")
        self.outlier_columns = as_list(outlier_columns) or [outcome, target]
        require_numeric(self.data, [*variables, *self.outlier_columns])
        if add_intercept and "const" in variables:
            raise InvalidColumnError('"const" is reserved for the intercept; rename that column.')

        self.time_column = time_column
        self.sample_period = None if sample_period is None else check_period(sample_period)
        self.sample_query = sample_query
        self.cov_type = cov_type
        self.add_intercept = add_intercept
        self.missing = missing
        self.thresholds = Thresholds(alpha, magnitude_threshold, zero_tolerance)

    def _baseline_spec(self) -> Specification:
        return Specification(
            spec_id="S00", description="Baseline", category="Baseline", changes={},
            controls=self.controls, period=self.sample_period,
            queries=(self.sample_query,) if self.sample_query else (), cov_type=self.cov_type,
        )

    def _sample(self, spec: Specification, data: pd.DataFrame | None = None):
        return build_sample(
            self.data if data is None else data, spec, self.outcome, self.target,
            self.time_column, self.missing, self.outlier_columns)

    def _fit(self, spec: Specification, data: pd.DataFrame | None = None) -> SpecResult:
        return fit_specification(
            self._sample(spec, data), spec, self.outcome, self.target,
            self.thresholds.alpha, self.add_intercept)

    def _check_columns(self, specs: list[Specification]) -> None:
        for spec in specs:
            require_numeric(self.data, spec.controls)
            if self.add_intercept and "const" in spec.controls:
                raise InvalidColumnError('"const" is reserved for the intercept.')
            if spec.period is not None:
                if self.time_column not in self.data.columns:
                    raise InvalidColumnError(
                        f"Sample periods need column {self.time_column!r}; set time_column.")
                if self.data[self.time_column].isna().any():
                    raise DataError(f"Time column {self.time_column!r} has missing values.")

    def _same_sample_delta(
        self, baseline: SpecResult, variant: SpecResult
    ) -> float:
        """Change due to the specification alone, holding rows fixed.

        Both specifications are estimated on the rows the two have in common.
        Changes that only alter the sample or the covariance estimator give zero.
        """
        spec, base_spec = variant.spec, baseline.spec
        if (spec.controls == base_spec.controls
                and spec.functional_form == base_spec.functional_form):
            return 0.0
        if variant.row_ids == baseline.row_ids:
            return variant.effect - baseline.effect
        common = self.data.loc[sorted(variant.row_ids & baseline.row_ids)]
        try:
            return (self._fit(spec, common).effect - self._fit(base_spec, common).effect)
        except RegressionError as exc:
            warnings.warn(f"[{spec.spec_id}] same-sample comparison unavailable: {exc}",
                          stacklevel=3)
            return np.nan

    def run(self, variations: Mapping[str, Any] | None = None) -> "AuditResults":
        """Estimate the baseline and one specification per requested alternative.

        A variant that cannot be estimated is kept with ``status="failed"`` and a
        warning. A failing baseline raises ``RegressionError``.
        """
        base_spec = self._baseline_spec()
        variants = generate_variants(
            base_spec, variations or {}, self.outcome, self.target)
        self._check_columns([base_spec, *variants])
        baseline = self._fit(base_spec)

        results = [baseline]
        rows = []
        for spec in variants:
            try:
                result = self._fit(spec)
            except RegressionError as exc:
                warnings.warn(f"[{spec.spec_id}] {spec.description} failed: {exc}", stacklevel=2)
                result = SpecResult(spec=spec, status="failed", error=str(exc))
            results.append(result)

            row = {
                "spec_id": spec.spec_id, "category": spec.category,
                "description": spec.description, "status": result.status, "error": result.error,
            }
            if result.ok:
                metrics = compare(
                    baseline, result, self.thresholds.alpha, self.thresholds.zero_tolerance)
                same = self._same_sample_delta(baseline, result)
                row.update(
                    effect=result.effect, **metrics,
                    sample_changed=result.row_ids != baseline.row_ids,
                    delta_same_sample=same, delta_from_sample=metrics["delta"] - same,
                )
            rows.append(row)
        return AuditResults(self, results, pd.DataFrame(rows, columns=_COMPARISON_COLUMNS))


_COMPARISON_COLUMNS = [
    "spec_id", "category", "description", "status", "error", "effect", "delta", "abs_delta",
    "percentage_change", "delta_in_baseline_se", "sign_reversal", "significance_change", "ci_overlap",
    "se_change", "se_pct_change", "r_squared_change", "sample_changed", "delta_same_sample",
    "delta_from_sample",
]


class AuditResults:
    """Stored estimates and diagnostics of one audit run."""

    def __init__(
        self, audit: SpecificationAudit, results: list[SpecResult], comparisons: pd.DataFrame
    ) -> None:
        self.outcome, self.target = audit.outcome, audit.target
        self.thresholds = audit.thresholds
        self.results = {r.spec.spec_id: r for r in results}
        self.baseline = results[0]
        self._comparisons = comparisons
        self.data = audit.data
        self.config = {
            "outcome": audit.outcome, "target": audit.target, "controls": list(audit.controls),
            "time_column": audit.time_column, "sample_period": audit.sample_period,
            "sample_query": audit.sample_query, "cov_type": audit.cov_type,
            "add_intercept": audit.add_intercept, "missing": audit.missing,
            "outlier_columns": audit.outlier_columns, **asdict(audit.thresholds),
        }
        self.data_sha256 = data_fingerprint(audit.data)

    def summary(self) -> pd.DataFrame:
        """One row per specification, baseline first."""
        rows = []
        for r in self.results.values():
            rows.append({
                "spec_id": r.spec.spec_id, "category": r.spec.category,
                "description": r.spec.description, "status": r.status,
                "n_obs": r.n_obs if r.ok else None, "cov_type": r.spec.cov_type,
                "effect": r.effect, "std_error": r.std_error, "ci_low": r.ci_low,
                "ci_high": r.ci_high, "p_value": r.p_value, "r_squared": r.r_squared,
                "adj_r_squared": r.adj_r_squared, "n_outside_period": r.n_outside_period,
                "n_filtered": r.n_filtered, "n_missing": r.n_missing,
                "n_outliers": r.n_outliers, "changes": dict(r.spec.changes), "error": r.error,
            })
        return pd.DataFrame(rows).astype({"n_obs": "Int64"})

    def comparisons(self) -> pd.DataFrame:
        """Sensitivity metrics for every alternative specification."""
        return self._comparisons.copy()

    def sensitivity(self) -> pd.DataFrame:
        """Decision categories ranked by largest absolute change (descriptive)."""
        return rank_decisions(self._comparisons)

    def classification(self) -> Classification:
        """Stability label and the flags behind it."""
        return classify(
            self.baseline.effect, self.baseline.p_value, self._comparisons, self.thresholds)

    def plot(self, kind: str = "coefficients"):
        """Return a matplotlib figure: coefficients, changes, intervals or ranking."""
        import matplotlib.pyplot as plt

        return visualization.make_figure(self, kind, plt.figure)

    def save_plots(self, directory: str | Path, dpi: int = 150) -> list[Path]:
        """Write all four figures as PNG files."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for kind in visualization.PLOT_KINDS:
            path = directory / f"{kind}.png"
            visualization.make_figure(self, kind).savefig(path, dpi=dpi)
            paths.append(path)
        return paths

    def report(
        self, path: str | Path, research_question: str | None = None,
        data_note: str | None = None,
    ) -> Path:
        """Write a self-contained HTML report and return its path."""
        path = Path(path)
        path.write_text(
            reporting.render(self, research_question, data_note), encoding="utf-8")
        return path
