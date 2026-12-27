"""Synthetic data for examples and tests. Not evidence about any real economy."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_growth_data(n_per_year: int = 20, seed: int = 42) -> pd.DataFrame:
    """Independent synthetic economy-year observations for 1980 to 2019.

    Built-in sensitivity scenarios (the data-generating process is known):

    * The slope of growth on investment is 0.25 before 2000 and zero from 2000.
    * Government spending lowers growth and is negatively correlated with
      investment, so omitting it raises the investment coefficient.
    * About 1% of rows are boom observations with very high investment and growth.
    """
    if n_per_year < 1:
        raise ValueError("n_per_year must be at least 1.")
    rng = np.random.default_rng(seed)
    year = np.repeat(np.arange(1980, 2020), n_per_year)
    n = year.size
    spending = rng.normal(18, 3, n)
    investment = 22 - 0.6 * (spending - 18) + rng.normal(0, 3, n)
    inflation = np.clip(rng.normal(4, 2, n), -1, None)
    interest = 2 + 0.7 * inflation + rng.normal(0, 1, n)
    slope = np.where(year < 2000, 0.25, 0.0)
    growth = (2.5 + slope * (investment - 22) - 0.15 * (spending - 18)
              - 0.12 * (inflation - 4) - 0.08 * (interest - 4.8) + rng.normal(0, 1.2, n))

    booms = rng.choice(n, size=max(1, n // 100), replace=False)
    investment[booms] += rng.uniform(10, 15, booms.size)
    growth[booms] += rng.uniform(5, 8, booms.size)

    return pd.DataFrame({
        "Year": year, "GDP_growth": growth, "Investment": investment, "Inflation": inflation,
        "Interest_rate": interest, "Government_spending": spending,
    })
