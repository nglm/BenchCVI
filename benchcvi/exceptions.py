class InconsistentLogError(Exception):
    """
    Raised when a log references files inconsistent with the current state.
    """

class ConfigurationError(Exception):
    """
    Raised when a configuration is invalid, inconsistent, or impossible.

    For example, a dataset should not have more clusters than the
    provided k range.
    """