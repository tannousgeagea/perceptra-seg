"""The result of segmenting one object."""

import base64
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class SegmentationResult:
    """A mask and its metadata; only the output formats that were requested are filled in.

    Attributes:
        mask: HxW uint8 array, when "numpy" was requested
        polygons: Outlines as lists of (x, y), when "polygons" was requested
        rle: ``{"size": [h, w], "counts": [...]}``, when "rle" was requested
            (see ``utils.mask_utils.mask_to_rle`` for the encoding)
        png_bytes: PNG-encoded mask, when "png" was requested
        score: Model confidence (0-1)
        area: Number of mask pixels
        bbox: (x1, y1, x2, y2) of the mask, None if it is empty
        latency_ms: Processing time attributed to this result
        model_info: Model name, backend and device
        request_id: Unique identifier of this result
        text_label: Prompt that produced it (set by ``segment_from_text_batch_merged``)
        metadata: Free for the caller's use
    """

    mask: np.ndarray | None = None
    polygons: list[list[tuple[float, float]]] | None = None
    rle: dict[str, Any] | None = None
    png_bytes: bytes | None = None
    score: float = 0.0
    area: int = 0
    bbox: tuple[int, int, int, int] | None = None
    latency_ms: float = 0.0
    model_info: dict[str, Any] = field(default_factory=dict)
    request_id: str = ""
    text_label: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form; the numpy mask is never included."""
        result: dict[str, Any] = {
            "score": self.score,
            "area": self.area,
            "bbox": self.bbox,
            "latency_ms": self.latency_ms,
            "model_info": self.model_info,
            "request_id": self.request_id,
        }
        if self.rle is not None:
            result["rle"] = self.rle
        if self.polygons is not None:
            result["polygons"] = self.polygons
        if self.png_bytes is not None:
            result["png_base64"] = base64.b64encode(self.png_bytes).decode()
        return result
