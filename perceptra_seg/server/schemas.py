"""Request and response bodies of the /v1/segment endpoints."""

from typing import Any

from pydantic import BaseModel, Field


class PointPrompt(BaseModel):
    x: int
    y: int
    label: int = Field(..., ge=0, le=1, description="1 for positive, 0 for negative")


class SegmentBoxRequest(BaseModel):
    image: str = Field(..., description="Base64-encoded image or URL")
    box: list[int] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    output_formats: list[str] = Field(default=["rle"], description="Output formats")
    strategy: str = Field(default="largest", description="Accepted for compatibility; a box gives one mask")


class SegmentPointsRequest(BaseModel):
    image: str
    points: list[PointPrompt] = Field(..., min_length=1)
    output_formats: list[str] = Field(default=["rle"])


class SegmentRequest(BaseModel):
    """Several boxes and/or one point set."""

    image: str
    boxes: list[list[int]] | None = None
    points: list[PointPrompt] | None = None
    strategy: str = Field(default="largest")
    output_formats: list[str] = Field(default=["rle"])


class SegmentTextRequest(BaseModel):
    """SAM3 only."""

    image: str = Field(..., description="Base64-encoded image or URL")
    text: str = Field(..., min_length=1, max_length=500, description="Natural language prompt")
    box: list[int] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
        description="Optional [x1, y1, x2, y2] positive exemplar refining the text prompt",
    )
    output_formats: list[str] = Field(default=["rle", "polygons"])


class SegmentTextBatchRequest(BaseModel):
    """Several text prompts against one image, sharing a single encoding (SAM3 only)."""

    image: str = Field(..., description="Base64-encoded image or URL")
    texts: list[str] = Field(..., min_length=1, max_length=50)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    output_formats: list[str] = Field(default=["rle", "polygons"])


class SegmentExemplarRequest(BaseModel):
    """SAM3 only."""

    image: str = Field(..., description="Base64-encoded image or URL")
    exemplar_box: list[int] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2] pixel coords")
    output_formats: list[str] = Field(default=["rle", "polygons"])


class SegmentAutoRequest(BaseModel):
    """SAM v1/v2 only."""

    image: str = Field(..., description="Base64-encoded image or URL")
    points_per_side: int = Field(default=32, ge=8, le=64)
    pred_iou_thresh: float = Field(default=0.88, ge=0.0, le=1.0)
    stability_score_thresh: float = Field(default=0.95, ge=0.0, le=1.0)
    output_formats: list[str] = Field(default=["rle", "polygons"])


class SegmentationResponse(BaseModel):
    rle: dict[str, Any] | None = None
    png_base64: str | None = None
    polygons: list[list[list[float]]] | None = None
    score: float
    area: int
    bbox: list[int] | None = None
    latency_ms: float
    model_info: dict[str, Any]
    request_id: str
