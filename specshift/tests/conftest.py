import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot  # noqa: E402

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    n = 200
    z = rng.normal(size=n)
    w = rng.normal(size=n)
    x = 10 + z + rng.normal(size=n)
    y = 1 + 0.5 * x - 0.8 * z + 0.3 * w + rng.normal(size=n)
    return pd.DataFrame({"y": y, "x": x, "z": z, "w": w, "Year": np.repeat(np.arange(2000, 2020), 10)})


def ols(frame, regressors, outcome="y"):
    """Reference estimator independent of statsmodels: (beta, classical SE, HC1 SE, X)."""
    X = np.column_stack([np.ones(len(frame)), *[np.asarray(r, float) for r in regressors]])
    y = frame[outcome].to_numpy(float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    classical = np.sqrt(np.diag(bread) * (resid @ resid) / (n - k))
    meat = X.T @ (X * resid[:, None] ** 2)
    hc1 = np.sqrt(np.diag(bread @ meat @ bread) * n / (n - k))
    return beta, classical, hc1, X


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    matplotlib.pyplot.close("all")
