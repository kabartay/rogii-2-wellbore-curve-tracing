"""Error hierarchy: every deliberate error is a ``WctError`` that also derives from the nearest built-in.

Messages name the offending well, file or key, so that a failure can be acted on without a debugger.
"""


class WctError(Exception):
    """Base class of every deliberate error raised by this package."""


class AnnotationError(WctError, ValueError):
    """A curves or zone cell that cannot be parsed."""


class SubmissionError(WctError, ValueError):
    """Predictions that break a submission limit or the file format."""


class ConfigurationError(WctError, ValueError):
    """An unknown registry key, an invalid setting or a contradictory command line."""


class DataNotFoundError(WctError, FileNotFoundError):
    """A competition file or folder that is not where the data layout expects it."""


class RunConflictError(WctError, ValueError):
    """A run directory that already holds results made with different settings."""


class ResultStoreError(WctError, OSError):
    """A run file that is missing or corrupt."""


class MetricError(WctError, RuntimeError):
    """The official metric could not be loaded or refused its input."""
