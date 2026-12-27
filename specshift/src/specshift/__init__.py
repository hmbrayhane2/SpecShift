"""SpecShift: one-decision-at-a-time sensitivity audits for OLS regression."""
from .audit import AuditResults, SpecificationAudit
from .classification import Classification, Thresholds
from .datasets import make_growth_data
from .exceptions import (
    DataError, InvalidColumnError, InvalidConfigurationError, MissingDataError,
    RegressionError, SpecShiftError,
)

__version__ = "0.1.0"
__all__ = [
    "SpecificationAudit", "AuditResults", "Classification", "Thresholds", "make_growth_data",
    "SpecShiftError", "InvalidConfigurationError", "DataError", "InvalidColumnError",
    "MissingDataError", "RegressionError",
]
