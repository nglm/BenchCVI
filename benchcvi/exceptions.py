class InconsistentLogError(Exception):
    """
    Raised when a log references files inconsistent with the current state.
    """

class ConfigurationError(Exception):
    """
    Raised when a configuration is invalid, inconsistent, or impossible.

    For example, a dataset should not have more clusters than the
    provided k range. Or, in the case of clustering methods not based on
    k, if model ids are not consistent between ``"model"``,
    ``"model_kw"`` and ``"fit_predict_kw"``, or if the ids are not
    strings (to avoid confusion with integer keys). Note that even
    strings that could be interpreted as ints are not allowed as model
    ids.
    """