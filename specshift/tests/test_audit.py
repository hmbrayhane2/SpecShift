import base64
import re

import numpy as np
import pandas as pd
import pytest
from conftest import ols

from specshift import (
    DataError, InvalidColumnError, InvalidConfigurationError, MissingDataError,
    RegressionError, SpecificationAudit, make_growth_data,
)


def audit(df, **kwargs):
    return SpecificationAudit(df, "y", "x", ["z"], **kwargs)


def test_sign_reversal_and_significance_end_to_end():
    rng = np.random.default_rng(1)
    z = rng.normal(size=500)
    x = z + rng.normal(scale=0.5, size=500)
    y = -x + 3 * z + rng.normal(scale=0.5, size=500)
    results = audit(pd.DataFrame({"y": y, "x": x, "z": z})).run({"remove_control": "z"})
    row = results.comparisons().iloc[0]
    assert results.baseline.effect < 0 < row.effect
    assert row.sign_reversal and not row.ci_overlap
    assert results.classification().label == "Sign-sensitive"


def test_significance_lost_in_subsample():
    x = np.tile(np.arange(20.0), 10)
    noise = np.tile(np.repeat([1.0, -1.0], 10), 10)
    related = np.repeat([1, 0], 100)  # second half: y does not depend on x
    y = related * x + noise * np.tile([1.0, -1.0], 100)
    data = pd.DataFrame({"y": y, "x": x, "related": related})
    results = SpecificationAudit(data, "y", "x").run(
        {"sample_filter": {"unrelated half": "related == 0"}})
    assert results.baseline.p_value < 0.05 <= results.results["S01"].p_value
    assert results.comparisons().significance_change[0] == "lost"


def test_comparison_metrics_are_consistent(df):
    results = audit(df).run({"add_control": ["w"]})
    row, base, alt = results.comparisons().iloc[0], results.baseline, results.results["S01"]
    assert row.delta == pytest.approx(alt.effect - base.effect)
    assert row.percentage_change == pytest.approx(100 * row.delta / abs(base.effect))
    assert row.se_change == pytest.approx(alt.std_error - base.std_error)
    assert row.r_squared_change == pytest.approx(alt.r_squared - base.r_squared)
    assert row.r_squared_change > 0 and not row.sample_changed
    assert row.delta_from_sample == pytest.approx(0)


@pytest.mark.parametrize("variation, controls", [
    ({"add_control": "w"}, ["z"]), ({"remove_control": "w"}, ["z", "w"])])
def test_missing_data_separates_sample_and_specification_effects(df, variation, controls):
    df.loc[df.index[:40], "w"] = np.nan
    a = SpecificationAudit(df, "y", "x", controls, missing="drop")
    results = a.run(variation)
    row = results.comparisons().iloc[0]
    complete = df.dropna()
    with_w = ols(complete, [complete.x, complete.z, complete.w])[0][1]
    without_w = ols(complete, [complete.x, complete.z])[0][1]
    expected = with_w - without_w if "add_control" in variation else without_w - with_w
    assert row.sample_changed
    assert row.delta_same_sample == pytest.approx(expected)
    assert row.delta_from_sample == pytest.approx(row.delta - expected)
    assert {results.baseline.n_missing, results.results["S01"].n_missing} == {0, 40}


def test_missing_data_raises_by_default(df):
    df.loc[3, "x"] = np.nan
    with pytest.raises(MissingDataError, match="'x': 1"):
        audit(df).run()
    assert audit(df, missing="drop").run().baseline.n_obs == 199


@pytest.mark.parametrize("kwargs", [
    {"outcome": "nope"}, {"target": "nope"}, {"controls": ["nope"]}])
def test_invalid_columns(df, kwargs):
    args = {"outcome": "y", "target": "x", "controls": ["z"], **kwargs}
    with pytest.raises(InvalidColumnError, match="nope"):
        SpecificationAudit(df, **args)


def test_non_numeric_and_infinite(df):
    with pytest.raises(InvalidColumnError, match="numeric"):
        audit(df.assign(z="a"))
    with pytest.raises(DataError, match="infinite"):
        audit(df.assign(z=np.inf))


@pytest.mark.parametrize("variations", [
    {"typo": 1}, {"add_control": "z"}, {"add_control": "x"}, {"remove_control": "w"},
    {"outlier_threshold": -1}, {"outlier_threshold": "3"}, {"functional_form": "cube"},
    {"cov_type": "nonrobust"}, {"sample_period": [(2010, 2000)]},
    {"sample_filter": ["w > 0"]}, {"sample_filter": {"bad": "nope > 0"}},
    {"sample_filter": {"not boolean": "w + 1"}},
])
def test_invalid_configuration(df, variations):
    with pytest.raises(InvalidConfigurationError):
        audit(df).run(variations)


def test_failed_variants_are_recorded_and_warned(df):
    df["copy_of_x"] = 2 * df.x
    df["negative"] = df.x - 100
    a = SpecificationAudit(df, "y", "negative", ["z"])
    with pytest.warns(UserWarning, match="failed"):
        results = a.run({"functional_form": "log", "sample_period": [(1900, 1901)],
                         "add_control": "w"})
    assert list(results.comparisons().status) == ["ok", "failed", "failed"]
    assert "0 observations" in results.results["S02"].error
    assert "> 0" in results.results["S03"].error
    assert results.classification().failed_specs == ("S02", "S03")
    with pytest.warns(UserWarning, match="rank deficient"):
        collinear = audit(df).run({"add_control": "copy_of_x"})
    assert collinear.sensitivity().empty
    assert collinear.classification().label == "Not assessed"


def test_failed_baseline_raises(df):
    with pytest.raises(RegressionError, match="rank deficient"):
        audit(df.assign(z=1.0)).run()


def test_report_and_plots(df, tmp_path):
    df = df.rename(columns={"w": "<b>w</b>"})
    results = audit(df).run({"add_control": "<b>w</b>", "outlier_threshold": 3})
    path = results.report(tmp_path / "r.html", research_question="Is <x> & y related?")
    html = path.read_text(encoding="utf-8")
    assert "Is &lt;x&gt; &amp; y related?" in html and "<b>w</b>" not in html
    for heading in ("Research question", "Dataset", "Baseline specification",
                    "Specifications tested", "Coefficient comparison", "Sensitivity ranking",
                    "Stability classification", "Limitations", "Methodological interpretation"):
        assert f"<h2>{heading}</h2>" in html
    assert f"{results.baseline.effect:.4g}" in html and results.data_sha256 in html
    images = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
    assert len(images) == 4
    assert all(base64.b64decode(i).startswith(b"\x89PNG") for i in images)
    assert not re.search(r'(src|href)="https?:', html)
    assert [p.stat().st_size > 1000 for p in results.save_plots(tmp_path / "plots")] == [True] * 4
    figure = results.plot("changes")
    widths = [bar.get_width() for bar in figure.axes[0].patches]
    assert widths == pytest.approx(list(results.comparisons().delta.astype(float)))
    with pytest.raises(InvalidConfigurationError):
        results.plot("pie")


def test_input_not_modified_and_run_deterministic(df):
    original = df.copy()
    first = audit(df).run({"add_control": "w"}).summary()
    pd.testing.assert_frame_equal(df, original)
    pd.testing.assert_frame_equal(first, audit(df).run({"add_control": "w"}).summary())


def test_synthetic_scenario():
    data = make_growth_data()
    pd.testing.assert_frame_equal(data, make_growth_data())
    results = SpecificationAudit(
        data, "GDP_growth", "Investment", ["Inflation", "Interest_rate"]
    ).run({"add_control": "Government_spending", "sample_period": [(2000, 2019)]})
    spending, late = results.results["S01"], results.results["S02"]
    assert spending.effect < results.baseline.effect
    assert late.effect < 0.5 * results.baseline.effect
    assert results.sensitivity().category[0] == "Sample period"
    assert results.classification().label in ("Highly sensitive", "Sign-sensitive")
