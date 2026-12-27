import numpy as np
import pytest
from conftest import ols
from scipy import stats

from specshift import SpecificationAudit


def audit(df, **kwargs):
    return SpecificationAudit(df, "y", "x", ["z"], **kwargs)


def test_baseline_matches_reference(df):
    base = audit(df).run().baseline
    beta, se, _, X = ols(df, [df.x, df.z])
    assert base.effect == pytest.approx(beta[1])
    assert base.std_error == pytest.approx(se[1])
    np.testing.assert_allclose(base.coefficients["coefficient"], beta)
    assert list(base.coefficients.index) == ["const", "x", "z"]
    half = stats.t.ppf(0.975, len(df) - 3) * se[1]
    assert (base.ci_low, base.ci_high) == pytest.approx((beta[1] - half, beta[1] + half))
    assert base.p_value == pytest.approx(2 * stats.t.sf(abs(beta[1] / se[1]), len(df) - 3))
    resid = df.y - X @ beta
    r2 = 1 - (resid**2).sum() / ((df.y - df.y.mean()) ** 2).sum()
    assert base.r_squared == pytest.approx(r2)
    assert base.adj_r_squared == pytest.approx(1 - (1 - r2) * 199 / 197)
    assert base.n_obs == 200
    assert base.diagnostics["target_vif"] == pytest.approx(1 / (1 - np.corrcoef(df.x, df.z)[0, 1] ** 2))


def test_hc1_standard_error(df):
    results = audit(df).run({"cov_type": "HC1"})
    assert results.results["S01"].std_error == pytest.approx(ols(df, [df.x, df.z])[2][1])
    assert results.results["S01"].effect == pytest.approx(results.baseline.effect)


def test_no_intercept(df):
    base = audit(df, add_intercept=False).run().baseline
    X = df[["x", "z"]].to_numpy()
    assert base.effect == pytest.approx(np.linalg.lstsq(X, df.y, rcond=None)[0][0])


def test_add_and_remove_controls(df):
    results = audit(df).run({"add_control": ["w"], "remove_control": ["z"]})
    assert results.results["S01"].effect == pytest.approx(ols(df, [df.x, df.z, df.w])[0][1])
    assert results.results["S02"].effect == pytest.approx(ols(df, [df.x])[0][1])
    assert results.results["S01"].spec.controls == ("z", "w")
    assert results.results["S02"].spec.controls == ()


def test_outlier_rule(df):
    df.loc[0, "y"] = 100.0
    result = audit(df).run({"outlier_threshold": 3}).results["S01"]
    z = (df[["y", "x"]] - df[["y", "x"]].mean()) / df[["y", "x"]].std(ddof=1)
    kept = df[~(z.abs() > 3).any(axis=1)]
    assert result.n_outliers == len(df) - len(kept) >= 1
    assert result.row_ids == frozenset(kept.index)
    assert result.effect == pytest.approx(ols(kept, [kept.x, kept.z])[0][1])


def test_periods_are_inclusive_and_replace_baseline_period(df):
    results = audit(df, sample_period=(2000, 2009)).run({"sample_period": [(2010, 2019)]})
    late = df[df.Year >= 2010]
    assert results.baseline.n_obs == 100
    assert results.results["S01"].n_obs == 100
    assert results.results["S01"].effect == pytest.approx(ols(late, [late.x, late.z])[0][1])


def test_filters_combine_with_baseline_query(df):
    results = audit(df, sample_query="Year >= 2005").run({"sample_filter": {"w positive": "w > 0"}})
    kept = df[(df.Year >= 2005) & (df.w > 0)]
    result = results.results["S01"]
    assert result.n_obs == len(kept)
    assert result.effect == pytest.approx(ols(kept, [kept.x, kept.z])[0][1])


@pytest.mark.parametrize("form, transform, derivative", [
    ("log", np.log, lambda x: 1 / x),
    ("sqrt", np.sqrt, lambda x: 0.5 / np.sqrt(x)),
    ("asinh", np.arcsinh, lambda x: 1 / np.sqrt(1 + x**2)),
])
def test_transformations_report_average_marginal_effect(df, form, transform, derivative):
    result = audit(df).run({"functional_form": form}).results["S01"]
    beta, se, _, _ = ols(df, [transform(df.x), df.z])
    weight = derivative(df.x).mean()
    assert result.effect == pytest.approx(beta[1] * weight)
    assert result.std_error == pytest.approx(se[1] * weight)


def test_quadratic_average_marginal_effect(df):
    result = audit(df).run({"functional_form": "quadratic"}).results["S01"]
    beta, _, _, X = ols(df, [df.x, df.x**2, df.z])
    contrast = np.array([0, 1, 2 * df.x.mean(), 0])
    resid = df.y - X @ beta
    cov = np.linalg.inv(X.T @ X) * (resid @ resid) / (len(df) - 4)
    assert result.effect == pytest.approx(contrast @ beta)
    assert result.std_error == pytest.approx(np.sqrt(contrast @ cov @ contrast))
    row = beta[1] + 2 * beta[2] * df.x
    assert result.marginal_effect_range == pytest.approx((row.min(), row.max()))
