"""Exceptions raised by SpecShift."""


class SpecShiftError(Exception):
    """Base class for all SpecShift errors."""


class InvalidConfigurationError(SpecShiftError, ValueError):
    """An argument or variation request is invalid."""


class DataError(SpecShiftError, ValueError):
    """The data cannot be used as requested."""


class InvalidColumnError(DataError):
    """A requested column does not exist or has an unusable type."""


class MissingDataError(DataError):
    """Missing values were found while ``missing="raise"``."""


class RegressionError(SpecShiftError, RuntimeError):
    """A regression could not be estimated reliably."""
