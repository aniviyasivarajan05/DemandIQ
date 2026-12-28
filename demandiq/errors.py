"""Exceptions raised for problems the user can understand and fix."""


class DemandIQError(Exception):
    """Base class for all expected DemandIQ errors."""


class ConfigurationError(DemandIQError):
    """A setting is invalid or the environment cannot be prepared."""


class DatasetError(DemandIQError):
    """A dataset is missing, empty or cannot be read."""


class DataValidationError(DatasetError):
    """A dataset was read but its contents break the common sales format."""


class ReconciliationError(DatasetError):
    """Processed data does not match the raw files it came from."""
