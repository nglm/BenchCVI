class InconsistentLogError(Exception):
	"""Raised when a log references files inconsistent with the current state."""
	pass

class ConfigurationError(Exception):
	"""
	Raised when a configuration doesn't match the requirement or when a
	configuration is inconsistent or impossible, for example if a dataset
	has more cluster than the k range of clustering methods.
	"""