"""Errors raised by the SDK; the server maps them to HTTP status codes."""


class SegmentorError(Exception):
    """Base exception for all Segmentor errors."""


class ModelLoadError(SegmentorError):
    """Raised when model fails to load."""


class InvalidPromptError(SegmentorError):
    """Raised when prompt coordinates are invalid."""


class BackendError(SegmentorError):
    """Raised when backend operation fails."""


class ConfigError(SegmentorError):
    """Raised when configuration is invalid."""


class ImageLoadError(SegmentorError):
    """Raised when image cannot be loaded."""


class UnsupportedOperationError(SegmentorError):
    """Raised when the loaded model does not support the requested prompt type."""
