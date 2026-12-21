"""/v1/segment endpoints. Every one needs an API key and takes ``?model=`` to pick a model."""

from typing import Any

from fastapi import APIRouter, Depends, Request

from perceptra_seg.server.dependencies import decode_image, get_model, verify_api_key
from perceptra_seg.server.pool import LoadedModel
from perceptra_seg.server.schemas import (
    SegmentationResponse,
    SegmentAutoRequest,
    SegmentBoxRequest,
    SegmentExemplarRequest,
    SegmentPointsRequest,
    SegmentRequest,
    SegmentTextBatchRequest,
    SegmentTextRequest,
)

router = APIRouter(prefix="/segment", tags=["segmentation"], dependencies=[Depends(verify_api_key)])


@router.post("/box", response_model=SegmentationResponse)
async def segment_box(
    body: SegmentBoxRequest, request: Request, model: LoadedModel = Depends(get_model)
) -> dict[str, Any]:
    """Segment object from bounding box."""
    result = await model.run(
        "segment_from_box",
        image=await decode_image(body.image, request),
        box=tuple(body.box),
        output_formats=body.output_formats,
    )
    return result.to_dict()


@router.post("/points", response_model=SegmentationResponse)
async def segment_points(
    body: SegmentPointsRequest, request: Request, model: LoadedModel = Depends(get_model)
) -> dict[str, Any]:
    """Segment object from point prompts."""
    result = await model.run(
        "segment_from_points",
        image=await decode_image(body.image, request),
        points=[(p.x, p.y, p.label) for p in body.points],
        output_formats=body.output_formats,
    )
    return result.to_dict()


@router.post("/text", response_model=list[SegmentationResponse])
async def segment_text(
    body: SegmentTextRequest, request: Request, model: LoadedModel = Depends(get_model)
) -> list[dict[str, Any]]:
    """Segment all objects matching a text prompt, optionally refined by an exemplar box (SAM3 only)."""
    image = await decode_image(body.image, request)
    if body.box is not None:
        results = await model.run(
            "segment_from_text_and_box",
            image=image,
            text=body.text,
            box=tuple(body.box),
            output_formats=body.output_formats,
        )
    else:
        results = await model.run(
            "segment_from_text", image=image, text=body.text, output_formats=body.output_formats
        )
    return [r.to_dict() for r in results]


@router.post("/text/batch", response_model=dict[str, list[SegmentationResponse]])
async def segment_text_batch(
    body: SegmentTextBatchRequest, request: Request, model: LoadedModel = Depends(get_model)
) -> dict[str, list[dict[str, Any]]]:
    """Segment several concepts in one image with a shared encoding (SAM3 only)."""
    results = await model.run(
        "segment_from_text_batch",
        image=await decode_image(body.image, request),
        text_prompts=body.texts,
        min_score=body.min_score,
        output_formats=body.output_formats,
    )
    return {text: [r.to_dict() for r in items] for text, items in results.items()}


@router.post("/exemplar", response_model=list[SegmentationResponse])
async def segment_exemplar(
    body: SegmentExemplarRequest, request: Request, model: LoadedModel = Depends(get_model)
) -> list[dict[str, Any]]:
    """Find all objects visually similar to the exemplar box (SAM3 only)."""
    results = await model.run(
        "segment_from_exemplar_box",
        image=await decode_image(body.image, request),
        box=tuple(body.exemplar_box),
        output_formats=body.output_formats,
    )
    return [r.to_dict() for r in results]


@router.post("/auto", response_model=list[SegmentationResponse])
async def segment_auto(
    body: SegmentAutoRequest, request: Request, model: LoadedModel = Depends(get_model)
) -> list[dict[str, Any]]:
    """Auto-segment entire image with no prompts (SAM v1/v2 only)."""
    results = await model.run(
        "segment_auto",
        image=await decode_image(body.image, request),
        points_per_side=body.points_per_side,
        pred_iou_thresh=body.pred_iou_thresh,
        stability_score_thresh=body.stability_score_thresh,
        output_formats=body.output_formats,
    )
    return [r.to_dict() for r in results]


@router.post("", response_model=list[SegmentationResponse])
async def segment(
    body: SegmentRequest, request: Request, model: LoadedModel = Depends(get_model)
) -> list[dict[str, Any]]:
    """General segmentation endpoint supporting boxes and/or points."""
    results = await model.run(
        "segment",
        image=await decode_image(body.image, request),
        boxes=[tuple(box) for box in body.boxes] if body.boxes else None,
        points=[(p.x, p.y, p.label) for p in body.points] if body.points else None,
        strategy=body.strategy,
        output_formats=body.output_formats,
    )
    return [r.to_dict() for r in results]
