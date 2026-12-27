"""Sample construction and OLS estimation with statsmodels."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

from .exceptions import (
    InvalidConfigurationError, MissingDataError, RegressionError,
)
from .specifications import Specification

MAX_SCALED_CONDITION = 1e10


@dataclass
class Sample:
    """Rows used by a specification, with a count of every exclusion."""

    frame: pd.DataFrame
    n_outside_period: int = 0
    n_filtered: int = 0
    n_missing: int = 0
    n_outliers: int = 0


@dataclass
class SpecResult:
    """Outcome of estimating one specification.

    ``effect`` is the average marginal effect of the target in its original units.
    For the linear form it equals the OLS coefficient on the target.
    """

    spec: Specification
    status: str
    error: str | None = None
    n_obs: int = 0
    n_outside_period: int = 0
    n_filtered: int = 0
    n_missing: int = 0
    n_outliers: int = 0
    row_ids: frozenset = field(default_factory=frozenset, repr=False)
    effect: float = np.nan
    std_error: float = np.nan
    ci_low: float = np.nan
    ci_high: float = np.nan
    p_value: float = np.nan
    r_squared: float = np.nan
    adj_r_squared: float = np.nan
    marginal_effect_range: tuple[float, float] | None = None
    coefficients: pd.DataFrame | None = field(default=None, repr=False)
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def build_sample(
    data: pd.DataFrame, spec: Specification, outcome: str, target: str,
    time_column: str | None, missing: str, outlier_columns: list[str],
) -> Sample:
    """Apply period, filters, missing-value policy and outlier rule, in that order.

    ``data`` must have a unique positional index.
    """
    frame = data
    sample = Sample(frame)

    if spec.period is not None:
        start, end = spec.period
        try:
            keep = frame[time_column].between(start, end)
        except TypeError as exc:
            raise InvalidConfigurationError(
                f"Period {spec.period} is not comparable with column {time_column!r}."
            ) from exc
        sample.n_outside_period = int((~keep).sum())
        frame = frame[keep]

    for query in spec.queries:
        try:
            keep = frame.eval(query)
        except Exception as exc:  # pandas raises many types for a bad expression
            raise InvalidConfigurationError(f"Invalid sample filter {query!r}: {exc}") from exc
        if not isinstance(keep, pd.Series) or not pd.api.types.is_bool_dtype(keep):
            raise InvalidConfigurationError(f"Sample filter {query!r} is not a True/False rule.")
        keep = keep.fillna(False).astype(bool)
        sample.n_filtered += int((~keep).sum())
        frame = frame[keep]

    variables = [outcome, target, *spec.controls]
    incomplete = frame[variables].isna().any(axis=1)
    if incomplete.any():
        if missing == "raise":
            counts = frame[variables].isna().sum()
            raise MissingDataError(
                f"[{spec.spec_id}] missing values: {counts[counts > 0].to_dict()}. "
                'Clean the data, or pass missing="drop" to use complete cases '
                "(dropped rows are reported for every specification)."
            )
        sample.n_missing = int(incomplete.sum())
        frame = frame[~incomplete]

    if spec.outlier_threshold is not None and len(frame) > 1:
        values = frame[outlier_columns].astype(float)
        if values.isna().any().any():
            raise MissingDataError(
                f"[{spec.spec_id}] outlier_columns contain missing values; clean them first."
            )
        spread = values.std(ddof=1)
        if (spread == 0).any():
            raise RegressionError("Outlier z-scores are undefined: a screened column is constant.")
        extreme = ((values - values.mean()) / spread).abs().gt(spec.outlier_threshold).any(axis=1)
        sample.n_outliers = int(extreme.sum())
        frame = frame[~extreme]

    sample.frame = frame
    return sample


def _design(
    frame: pd.DataFrame, spec: Specification, target: str, add_intercept: bool
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return the design matrix, the AME contrast vector and row-level marginal effect weights."""
    x = frame[target].to_numpy(dtype=float)
    form = spec.functional_form
    if form in ("log", "sqrt") and (x <= 0).any():
        raise RegressionError(f"{form} form requires {target!r} > 0 in every row.")

    # term name -> (regressor values, derivative of the term with respect to x)
    terms = {
        "linear": lambda: {target: (x, np.ones_like(x))},
        "log": lambda: {f"log({target})": (np.log(x), 1 / x)},
        "sqrt": lambda: {f"sqrt({target})": (np.sqrt(x), 0.5 / np.sqrt(x))},
        "asinh": lambda: {f"asinh({target})": (np.arcsinh(x), 1 / np.sqrt(1 + x**2))},
        # Centring leaves the fit and the average marginal effect unchanged but avoids
        # the near-collinearity of x and x^2 when x is far from zero.
        "quadratic": lambda: {target: (x, np.ones_like(x)),
                              f"({target} - mean)^2": ((x - x.mean()) ** 2, 2 * (x - x.mean()))},
    }[form]()

    columns: dict[str, np.ndarray] = {}
    if add_intercept:
        columns["const"] = np.ones(len(frame))
    columns.update({name: values for name, (values, _) in terms.items()})
    for control in spec.controls:
        columns[control] = frame[control].to_numpy(dtype=float)
    design = pd.DataFrame(columns, index=frame.index)

    derivatives = np.zeros((len(frame), design.shape[1]))
    for name, (_, derivative) in terms.items():
        derivatives[:, design.columns.get_loc(name)] = derivative
    return design, derivatives.mean(axis=0), derivatives


def _diagnostics(result, design: pd.DataFrame, target: str) -> dict[str, float]:
    """Residual, collinearity and influence diagnostics."""
    exog = design.to_numpy()
    with_const = exog if "const" in design else sm.add_constant(exog, has_constant="add")
    _, jb_p, skew, kurtosis = jarque_bera(result.resid)
    out = {
        "breusch_pagan_p": float(het_breuschpagan(result.resid, with_const)[1]),
        "jarque_bera_p": float(jb_p),
        "residual_skew": float(skew),
        "residual_kurtosis": float(kurtosis),
        "condition_number": float(np.linalg.cond(exog)),
        "max_cooks_distance": float(np.max(result.get_influence().cooks_distance[0])),
    }
    # A variance inflation factor needs at least one other regressor besides the constant.
    if target in design and "const" in design and design.shape[1] > 2:
        out["target_vif"] = float(variance_inflation_factor(exog, design.columns.get_loc(target)))
    return out


def fit_specification(
    sample: Sample, spec: Specification, outcome: str, target: str,
    alpha: float = 0.05, add_intercept: bool = True,
) -> SpecResult:
    """Estimate one specification. Raises ``RegressionError`` if it cannot be trusted."""
    frame = sample.frame
    n = len(frame)
    n_params = len(spec.controls) + int(add_intercept) + (2 if spec.functional_form == "quadratic" else 1)
    if n <= n_params:
        raise RegressionError(f"Only {n} observations for {n_params} parameters.")

    y = frame[outcome].astype(float)
    if y.nunique() < 2:
        raise RegressionError(f"Outcome {outcome!r} is constant in this sample.")
    if frame[target].nunique() < 2:
        raise RegressionError(f"Target {target!r} is constant in this sample.")

    design, contrast, derivatives = _design(frame, spec, target, add_intercept)
    matrix = design.to_numpy()
    norms = np.linalg.norm(matrix, axis=0)
    scaled = matrix / np.where(norms == 0, 1, norms)
    if (norms == 0).any() or np.linalg.matrix_rank(scaled) < n_params:
        raise RegressionError(
            "Design matrix is rank deficient (perfect collinearity or a constant control). "
            f"Regressors: {list(design.columns)}"
        )
    if np.linalg.cond(scaled) > MAX_SCALED_CONDITION:
        raise RegressionError("Design matrix is too ill-conditioned for reliable estimates; "
                              "centre the variables or drop near-duplicates.")

    # statsmodels uses a pseudo-inverse, which silently discards directions when
    # columns differ enormously in magnitude; reject such designs before fitting.
    if np.linalg.matrix_rank(matrix) < n_params:
        raise RegressionError("Variables differ too much in magnitude for reliable estimates; "
                              "rescale or centre them.")
    model = sm.OLS(y, design, hasconst=add_intercept)
    unadjusted = model.fit()
    spread = y - y.mean() if add_intercept else y
    if unadjusted.ssr <= 1e-20 * float(spread @ spread):
        raise RegressionError("The regressors fit the outcome exactly, so there is no residual "
                              "variation to base inference on.")
    if spec.cov_type in ("HC2", "HC3"):
        leverage = unadjusted.get_influence().hat_matrix_diag
        if leverage.max() > 1 - 1e-8:
            raise RegressionError(f"{spec.cov_type} is undefined: at least one observation has "
                                  "leverage one. Use HC1 or remove the single-row indicator.")
    result = model.fit(cov_type=spec.cov_type, use_t=True)
    test = result.t_test(contrast[None, :])
    effect = float(np.squeeze(test.effect))
    std_error = float(np.squeeze(test.sd))
    if not (np.isfinite(effect) and np.isfinite(std_error) and std_error > 0):
        raise RegressionError("The effect or its standard error is not finite and positive "
                              "(check for perfect fit or observations with leverage one).")
    ci_low, ci_high = np.ravel(test.conf_int(alpha=alpha))
    intervals = result.conf_int(alpha=alpha)
    table = pd.DataFrame({
        "coefficient": result.params, "std_error": result.bse, "t": result.tvalues,
        "p_value": result.pvalues, "ci_low": intervals[0], "ci_high": intervals[1],
    })

    effect_range = None
    if spec.functional_form != "linear":
        row_effects = derivatives @ result.params.to_numpy()
        effect_range = (float(row_effects.min()), float(row_effects.max()))

    try:
        diagnostics = _diagnostics(result, design, target)
    except (np.linalg.LinAlgError, ValueError, ZeroDivisionError) as exc:
        raise RegressionError(f"Residual diagnostics failed: {exc}") from exc

    return SpecResult(
        spec=spec, status="ok", n_obs=n,
        n_outside_period=sample.n_outside_period, n_filtered=sample.n_filtered,
        n_missing=sample.n_missing, n_outliers=sample.n_outliers,
        row_ids=frozenset(frame.index), effect=effect, std_error=std_error,
        ci_low=float(ci_low), ci_high=float(ci_high), p_value=float(np.squeeze(test.pvalue)),
        r_squared=float(result.rsquared), adj_r_squared=float(result.rsquared_adj),
        marginal_effect_range=effect_range, coefficients=table, diagnostics=diagnostics,
    )
