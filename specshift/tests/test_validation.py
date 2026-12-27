"""Cross-checks against statsmodels' formula interface, edge cases and regressions for bugs."""
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from specshift import (
    InvalidConfigurationError, RegressionError, SpecificationAudit, Thresholds,
)
from specshift.classification import classify
from specshift.sensitivity import intervals_overlap, percentage_change, significance_change

FORMS = {
    "linear": ("y ~ x + z", lambda p, x: np.array([0, 1, 0])),
    "log": ("y ~ np.log(x) + z", lambda p, x: np.array([0, np.mean(1 / x), 0])),
    "sqrt": ("y ~ np.sqrt(x) + z", lambda p, x: np.array([0, np.mean(0.5 / np.sqrt(x)), 0])),
    "asinh": ("y ~ np.arcsinh(x) + z",
              lambda p, x: np.array([0, np.mean(1 / np.sqrt(1 + x**2)), 0])),
    "quadratic": ("y ~ x + I(x**2) + z", lambda p, x: np.array([0, 1, 2 * np.mean(x), 0])),
}
COVS = ["nonrobust", "HC0", "HC1", "HC2", "HC3"]


def run(data, controls=("z",), variations=None, **kwargs):
    return SpecificationAudit(data, "y", "x", list(controls), **kwargs).run(variations)


@pytest.mark.parametrize("cov", COVS)
@pytest.mark.parametrize("form", FORMS)
def test_every_form_and_covariance_matches_statsmodels(df, form, cov):
    formula, contrast = FORMS[form]
    reference = smf.ols(formula, df).fit(cov_type=cov, use_t=True)
    c = contrast(reference.params, df.x.to_numpy())
    test = reference.t_test(c[None, :])
    base = run(df, cov_type=cov)
    result = base if form == "linear" else run(df, variations={"functional_form": form}, cov_type=cov)
    result = result.results["S00" if form == "linear" else "S01"]
    assert result.effect == pytest.approx(float(np.squeeze(test.effect)), rel=1e-8)
    assert result.std_error == pytest.approx(float(np.squeeze(test.sd)), rel=1e-8)
    assert result.p_value == pytest.approx(float(np.squeeze(test.pvalue)), rel=1e-6)
    assert (result.ci_low, result.ci_high) == pytest.approx(tuple(np.ravel(test.conf_int())))
    assert result.r_squared == pytest.approx(reference.rsquared)


@pytest.mark.parametrize("cov", COVS)
def test_covariance_estimators_match_textbook_formulas(df, cov):
    X = np.column_stack([np.ones(len(df)), df.x, df.z])
    y = df.y.to_numpy()
    bread = np.linalg.inv(X.T @ X)
    resid = y - X @ (bread @ X.T @ y)
    n, k = X.shape
    h = np.einsum("ij,jk,ik->i", X, bread, X)
    weights = {"HC0": resid**2, "HC1": resid**2 * n / (n - k), "HC2": resid**2 / (1 - h),
               "HC3": resid**2 / (1 - h) ** 2}
    if cov == "nonrobust":
        covariance = bread * (resid @ resid) / (n - k)
    else:
        covariance = bread @ (X.T * weights[cov]) @ X @ bread
    assert run(df, cov_type=cov).baseline.std_error == pytest.approx(np.sqrt(covariance[1, 1]))


def test_intercept_is_applied_to_every_specification(df):
    results = run(df, variations={"add_control": "w"}, add_intercept=False)
    for spec_id, formula in (("S00", "y ~ x + z - 1"), ("S01", "y ~ x + z + w - 1")):
        result = results.results[spec_id]
        reference = smf.ols(formula, df).fit()
        assert "const" not in result.coefficients.index
        assert result.effect == pytest.approx(reference.params["x"])
        assert result.r_squared == pytest.approx(reference.rsquared)  # uncentred


@pytest.mark.parametrize("location", [1e3, 1e5, 1e6])
def test_quadratic_is_stable_for_large_values(location):
    rng = np.random.default_rng(3)
    u = rng.normal(size=300)
    data = pd.DataFrame({"x": location + u, "y": 2 * u + 0.3 * u**2 + rng.normal(size=300)})
    result = run(data, (), {"functional_form": "quadratic"}).results["S01"]
    centred = smf.ols("y ~ c + I(c**2)", data.assign(c=data.x - data.x.mean())).fit()
    assert result.effect == pytest.approx(centred.params["c"], rel=1e-7)
    assert result.std_error == pytest.approx(centred.bse["c"], rel=1e-7)


@pytest.mark.parametrize("make_control", [
    lambda df: df.z * 1e17,                                     # extreme magnitude
    lambda df: df.x * (1 + 1e-13 * df.w),                       # near-duplicate of x
])
def test_numerically_unreliable_designs_are_rejected(df, make_control):
    with pytest.raises(RegressionError):
        run(df.assign(bad=make_control(df)), ("bad",))


def test_exact_fit_is_rejected(df):
    with pytest.raises(RegressionError, match="exactly"):
        run(df.assign(y=2 * df.x + 1))


@pytest.mark.parametrize("cov", ["HC2", "HC3"])
def test_leverage_one_is_rejected_without_runtime_warnings(df, cov):
    df["single"] = (df.index == 0).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RegressionError, match="leverage one"):
            run(df, ("z", "single"), cov_type=cov)


def test_smallest_estimable_sample(df):
    assert run(df.iloc[:4]).baseline.n_obs == 4  # 3 parameters, 1 residual degree of freedom
    with pytest.raises(RegressionError, match="3 observations"):
        run(df.iloc[:3])


def test_nullable_and_boolean_dtypes(df, tmp_path):
    typed = df.assign(z=(df.z > 0).astype("boolean"), x=df.x.astype("Float64"))
    results = run(typed)
    reference = smf.ols("y ~ x + z", df.assign(z=(df.z > 0).astype(float))).fit()
    assert results.baseline.effect == pytest.approx(reference.params["x"])
    assert results.report(tmp_path / "r.html").exists()


def test_unhashable_unused_column(df):
    assert len(run(df.assign(tags=[[1]] * len(df))).data_sha256) == 64


def test_periods_accept_tuple_or_list_of_pairs(df):
    pairs = ((2000, 2009), (2010, 2019))
    for periods in (pairs, list(pairs)):
        assert list(run(df, variations={"sample_period": periods}).summary().n_obs) == [200, 100, 100]


@pytest.mark.parametrize("variations", [
    {"add_control": ["w", "w"]}, {"outlier_threshold": [3, 3.0]},
    {"sample_period": [(2000, 2001), (2000, 2001)]}, {"sample_period": [("a", 5)]},
])
def test_duplicate_or_incomparable_alternatives(df, variations):
    with pytest.raises(InvalidConfigurationError):
        run(df, variations=variations)


def test_exact_boundaries():
    assert significance_change(0.049999, 0.05, 0.05) == "lost"  # p == alpha is not significant
    assert percentage_change(1e-8, 1.0) != percentage_change(1e-8, 1.0)  # NaN at the tolerance
    assert percentage_change(2e-8, 4e-8) == pytest.approx(100)
    assert intervals_overlap(-1, 0, 0, 1)

    def label(pct):
        row = {"spec_id": "S01", "percentage_change": pct, "sign_reversal": False,
               "significance_change": "unchanged", "status": "ok"}
        return classify(1.0, 0.01, pd.DataFrame([row]), Thresholds()).label

    assert [label(50.0), label(-50.0), label(50.001)] == ["Stable", "Stable", "Highly sensitive"]


def test_insignificant_baseline_with_large_relative_change_is_qualified():
    row = {"spec_id": "S01", "percentage_change": 900.0, "sign_reversal": False,
           "significance_change": "unchanged", "status": "ok"}
    verdict = classify(0.001, 0.9, pd.DataFrame([row]), Thresholds())
    assert verdict.label == "Highly sensitive" and "close to zero" in verdict.explanation


def test_same_sample_split_when_rows_overlap_partially(df):
    df.loc[:39, "w"] = np.nan
    results = run(df, ("z",), {"add_control": "w", "sample_period": [(2010, 2019)]}, missing="drop")
    control, period = results.comparisons().itertuples()
    complete = df.dropna()
    expected = (smf.ols("y ~ x + z + w", complete).fit().params["x"]
                - smf.ols("y ~ x + z", complete).fit().params["x"])
    assert control.delta_same_sample == pytest.approx(expected)
    assert control.delta_same_sample + control.delta_from_sample == pytest.approx(control.delta)
    assert period.delta_same_sample == 0 and period.delta_from_sample == pytest.approx(period.delta)


def test_every_plot_handles_edge_cases(df):
    negative = df.assign(y=-df.x + 3 * df.z + df.w, x=df.x)
    for results in (run(df), run(negative, ("z",), {"remove_control": "z"}),
                    run(df.rename(columns={"w": "a_very_long_control_name_" * 4}), ("z",),
                        {"add_control": "a_very_long_control_name_" * 4})):
        for kind in ("coefficients", "changes", "intervals", "ranking"):
            figure = results.plot(kind)
            figure.canvas.draw()
            assert figure.axes[0].get_title() and figure.axes[0].get_xlabel()
