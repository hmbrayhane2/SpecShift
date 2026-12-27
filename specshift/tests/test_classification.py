import numpy as np
import pandas as pd
import pytest

from specshift import InvalidConfigurationError, Thresholds
from specshift.classification import classify


def table(*rows):
    """rows: (percentage_change, sign_reversal, significance_change[, status])"""
    return pd.DataFrame([
        {"spec_id": f"S{i:02d}", "percentage_change": r[0], "sign_reversal": r[1],
         "significance_change": r[2], "status": r[3] if len(r) > 3 else "ok"}
        for i, r in enumerate(rows, 1)])


@pytest.mark.parametrize("row, label", [
    ((10, False, "unchanged"), "Stable"),
    ((10, False, "lost"), "Directionally stable"),
    ((-80, False, "lost"), "Highly sensitive"),
    ((-180, True, "lost"), "Sign-sensitive"),
])
def test_labels_and_precedence(row, label):
    assert classify(1.0, 0.01, table(row), Thresholds()).label == label


def test_threshold_is_configurable_and_strict():
    rows = table((-50, False, "unchanged"))
    assert classify(1, 0.01, rows, Thresholds()).label == "Stable"
    assert classify(1, 0.01, rows, Thresholds(magnitude=0.4)).label == "Highly sensitive"


def test_near_zero_baseline_and_failures_are_disclosed():
    verdict = classify(0.0, 0.9, table((np.nan, False, "unchanged"),
                                       (np.nan, False, None, "failed")), Thresholds())
    assert verdict.label == "Stable"
    assert "not significant" in verdict.explanation and "near zero" in verdict.explanation
    assert verdict.failed_specs == ("S02",) and "failed" in verdict.explanation


def test_nothing_tested():
    verdict = classify(1, 0.01, table((np.nan, None, None, "failed")), Thresholds())
    assert verdict.label == "Not assessed"


@pytest.mark.parametrize("kwargs", [{"alpha": 0}, {"alpha": 1}, {"magnitude": 0},
                                    {"zero_tolerance": -1}])
def test_invalid_thresholds(kwargs):
    with pytest.raises(InvalidConfigurationError):
        Thresholds(**kwargs)
