"""perceptra-seg: segmentation with SAM v1/v2/v3 as an SDK, a REST server and a REST client.

SDK (needs torch and the SAM model code):
    >>> from perceptra_seg import Segmentor
    >>> seg = Segmentor(model="sam_v2", device="cuda")
    >>> result = seg.segment_from_box(image, box=(100, 100, 400, 400))
    >>> print(f"Score: {result.score}, Area: {result.area}")

Client for a running server (core dependencies only):
    >>> from perceptra_seg import SegmentorClient
    >>> client = SegmentorClient("http://localhost:29086", api_key="...")
    >>> masks = client.segment_text("truck.jpg", "wheel", model="sam_v3")

Server: ``perceptra-seg serve`` or ``uvicorn perceptra_seg.server.main:app``.
"""

from perceptra_seg.__version__ import __author__, __email__, __license__, __url__, __version__
from perceptra_seg.client import SegmentorAPIError, SegmentorClient
from perceptra_seg.config import SegmentorConfig
from perceptra_seg.core import Segmentor
from perceptra_seg.exceptions import (
    BackendError,
    ConfigError,
    ImageLoadError,
    InvalidPromptError,
    ModelLoadError,
    SegmentorError,
    UnsupportedOperationError,
)
from perceptra_seg.models import SegmentationResult

__all__ = [
    # SDK
    "Segmentor",
    "SegmentorConfig",
    "SegmentationResult",
    # Client
    "SegmentorClient",
    "SegmentorAPIError",
    # Exceptions
    "SegmentorError",
    "ModelLoadError",
    "InvalidPromptError",
    "ImageLoadError",
    "BackendError",
    "ConfigError",
    "UnsupportedOperationError",
    # Package metadata
    "__version__",
    "__author__",
    "__email__",
    "__license__",
    "__url__",
]
