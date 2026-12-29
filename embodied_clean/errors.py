class ConfigError(ValueError):
    """Configuration or input contract is invalid."""


class VerificationError(ValueError):
    """A published run failed integrity verification."""
