import numpy as np
import pandas as pd
import pytest

from specshift.sensitivity import (
    coefficient_difference, intervals_overlap, percentage_change, rank_decisions,
    sign_reversed, significance_change,
)


def test_difference_and_percentage():
    assert coefficient_difference(0.42, 0.18) == pytest.approx(-0.24)
    assert percentage_change(0.4, 0.3) == pytest.approx(-25)
    assert percentage_change(-0.4, -0.3) == pytest.approx(25)  # divides by |baseline|


@pytest.mark.parametrize("baseline", [0.0, 1e-12, -1e-12])
def test_percentage_undefined_near_zero(baseline):
    assert np.isnan(percentage_change(baseline, 1.0))


def test_sign_significance_overlap():
    assert sign_reversed(1, -1) and not sign_reversed(1, 2) and not sign_reversed(0, -1)
    assert significance_change(0.01, 0.2, 0.05) == "lost"
    assert significance_change(0.2, 0.01, 0.05) == "gained"
    assert significance_change(0.01, 0.02, 0.05) == "unchanged"
    assert significance_change(0.03, 0.03, 0.01) == "unchanged"
    assert intervals_overlap(0, 1, 1, 2) and not intervals_overlap(0, 1, 1.1, 2)


def test_ranking_uses_largest_absolute_change_and_skips_failures():
    rows = [("S01", "A", "ok", -0.07), ("S02", "B", "ok", 0.01), ("S03", "B", "ok", -0.24),
            ("S04", "C", "failed", np.nan), ("S05", "A", "failed", np.nan)]
    frame = pd.DataFrame(rows, columns=["spec_id", "category", "status", "delta"])
    frame["abs_delta"] = frame.delta.abs()
    frame["description"] = frame.spec_id
    frame["effect"] = 0.42 + frame.delta
    ranking = rank_decisions(frame)
    assert list(ranking.category) == ["B", "A"]
    assert list(ranking.largest_change_spec) == ["S03", "S01"]
    assert list(ranking.n_tested) == [2, 2] and list(ranking.n_succeeded) == [2, 1]
    assert ranking.median_abs_delta[0] == pytest.approx(0.125)
