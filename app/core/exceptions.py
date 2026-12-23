class DisasterLensError(Exception):
    """Base exception for DisasterLens AI pipeline errors."""


class VisionError(DisasterLensError):
    """Raised when aerial tile vision inference fails."""


class ClassificationError(DisasterLensError):
    """Raised when incident report semantic scoring fails."""


class FusionError(DisasterLensError):
    """Raised when multimodal fusion encounters invalid input."""


class StorageError(DisasterLensError):
    """Raised when SQLite persistence operations fail."""
