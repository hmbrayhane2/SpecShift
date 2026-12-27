"""Validation and reproducibility helpers."""
from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .exceptions import DataError, InvalidColumnError, InvalidConfigurationError


def as_list(value: object) -> list:
    """Wrap a scalar (or string) in a list; copy lists and tuples."""
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def require_numeric(data: pd.DataFrame, columns: Sequence[str]) -> None:
    """Check that columns exist, are real-valued numeric and contain no infinities."""
    for column in columns:
        if column not in data.columns:
            raise InvalidColumnError(
                f"Column {column!r} is not in the data. Available: {list(data.columns)}"
            )
        series = data[column]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_complex_dtype(series):
            raise InvalidColumnError(
                f"Column {column!r} must be real-valued numeric, but has dtype {series.dtype}. "
                "Encode categorical variables (for example as dummies) before the audit."
            )
        if np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).any():
            raise DataError(f"Column {column!r} contains infinite values.")


def check_period(period: object) -> tuple[float, float]:
    """Validate an inclusive ``(start, end)`` pair."""
    if not isinstance(period, (tuple, list)) or len(period) != 2:
        raise InvalidConfigurationError(f"A sample period must be (start, end), got {period!r}.")
    start, end = period
    try:
        backwards = start > end
    except TypeError as exc:
        raise InvalidConfigurationError(f"Period bounds are not comparable: {period!r}.") from exc
    if backwards:
        raise InvalidConfigurationError(f"Sample period starts after it ends: {period!r}.")
    return start, end


def data_fingerprint(data: pd.DataFrame) -> str:
    """SHA-256 of column names and row values, to identify the dataset in reports."""
    digest = hashlib.sha256(repr(list(data.columns)).encode())
    try:
        hashes = pd.util.hash_pandas_object(data, index=True)
    except TypeError:  # cells such as lists are unhashable; hash their text form
        hashes = pd.util.hash_pandas_object(data.astype(str), index=True)
    digest.update(hashes.to_numpy().tobytes())
    return digest.hexdigest()
