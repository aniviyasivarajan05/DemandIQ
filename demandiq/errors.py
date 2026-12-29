"""Exceptions raised for problems the user can understand and fix."""


class DemandIQError(Exception):
    """Base class for all expected DemandIQ errors."""


class ConfigurationError(DemandIQError):
    """A setting is invalid or the environment cannot be prepared."""


class DatasetError(DemandIQError):
    """A dataset is missing, empty or cannot be read."""


class DataValidationError(DatasetError):
    """A dataset was read but its contents break its table format."""


class UnsupportedAnalysisError(DemandIQError):
    """A dataset does not record what an analysis needs."""


class ReconciliationError(DatasetError):
    """Processed data does not match the raw files it came from."""


class DatabaseError(DemandIQError):
    """The database cannot be reached, or refused an operation."""
