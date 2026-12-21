"""Segmentor: one loaded SAM model plus prompt validation, mask clean-up and output encoding."""

import logging
import time
import uuid
from typing import Any, Literal

import numpy as np

from perceptra_seg.backends import BaseSAMBackend, Box, Point, create_backend
from perceptra_seg.config import SegmentorConfig
from perceptra_seg.exceptions import BackendError, InvalidPromptError, UnsupportedOperationError
from perceptra_seg.models import SegmentationResult
from perceptra_seg.utils.image_io import ImageInput, load_image
from perceptra_seg.utils.mask_utils import (
    apply_morphology,
    compute_iou,
    mask_to_png_bytes,
    mask_to_polygons,
    mask_to_rle,
    remove_small_components,
)

logger = logging.getLogger(__name__)

# Segmentor(model="sam_v2", device="cpu") instead of spelling out the config section.
_SHORTCUTS = {
    "model": ("model", "name"),
    "backend": ("runtime", "backend"),
    "device": ("runtime", "device"),
    "precision": ("runtime", "precision"),
    "checkpoint_path": ("model", "checkpoint_path"),
    "encoder_variant": ("model", "encoder_variant"),
}


class Segmentor:
    """Segmentation with SAM v1, v2 or v3.

    Geometric prompts (box, points) work with every model and return one object per prompt.
    Concept prompts (text, exemplar box) need ``sam_v3`` and return every matching instance.
    Automatic segmentation needs ``sam_v1`` or ``sam_v2``. Asking a model for something it
    cannot do raises ``UnsupportedOperationError``.

    Args:
        config: Full configuration; defaults to ``SegmentorConfig()``.
        **kwargs: Overrides applied on top of ``config``: a shortcut (``model``, ``backend``,
            ``device``, ``precision``, ``checkpoint_path``, ``encoder_variant``), a dotted
            path (``**{"outputs.min_area_ratio": 0.01}``) or a bare field name that is
            looked up in every section.

    Images may be a numpy array, a PIL image, encoded bytes, a file path or an http(s) URL.
    ``output_formats`` selects which of ``rle``, ``png``, ``polygons`` and ``numpy`` are filled
    in on the results; it defaults to ``config.outputs.default_formats``.
    """

    def __init__(self, config: SegmentorConfig | None = None, **kwargs: Any) -> None:
        config = config or SegmentorConfig()
        for key, value in kwargs.items():
            if "." in key:
                section, field = key.split(".", 1)
                if hasattr(config, section):
                    setattr(getattr(config, section), field, value)
            elif key in _SHORTCUTS:
                section, field = _SHORTCUTS[key]
                setattr(getattr(config, section), field, value)
            else:
                for section in type(config).model_fields:
                    if hasattr(getattr(config, section), key):
                        setattr(getattr(config, section), key, value)
                        break
                else:
                    logger.warning("Unknown config parameter: %s", key)

        self.config = config
        self.backend: BaseSAMBackend | None = None
        self._load_backend()

    # --- Lifecycle ---

    def _load_backend(self) -> None:
        self.backend = create_backend(self.config)
        logger.info("Loaded backend: %s_%s", self.config.runtime.backend, self.config.model.name)

    def set_backend(self, backend_name: str) -> None:
        """Reload the model on a different runtime backend."""
        if self.backend is not None:
            self.backend.close()
        self.config.runtime.backend = backend_name  # type: ignore[assignment]
        self._load_backend()

    def warmup(self, image_size: tuple[int, int] | None = None) -> None:
        """Run one dummy forward pass so the first real request does not pay for it."""
        height, width = image_size or (1024, 1024)
        logger.info("Warming up model...")
        try:
            self.segment_from_box(np.zeros((height, width, 3), dtype=np.uint8), (100, 100, 200, 200))
            logger.info("Warmup complete")
        except Exception as e:
            logger.warning("Warmup failed: %s", e)

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()
            self.backend = None

    def __enter__(self) -> "Segmentor":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # --- Geometric prompts: one object per prompt ---

    def segment_from_box(
        self, image: ImageInput, box: Box, *, output_formats: list[str] | None = None
    ) -> SegmentationResult:
        """The object inside ``box`` (x1, y1, x2, y2 in pixels)."""
        start = time.time()
        img = load_image(image)
        self._validate_box(box, img.shape)
        mask, score = self._backend_method("infer_from_box")(img, box)
        return self._result(mask, score, self._formats(output_formats), _elapsed_ms(start))

    def segment_from_points(
        self, image: ImageInput, points: list[Point], *, output_formats: list[str] | None = None
    ) -> SegmentationResult:
        """The object selected by ``(x, y, label)`` points; label 1 = positive, 0 = negative."""
        start = time.time()
        img = load_image(image)
        self._validate_points(points, img.shape)
        mask, score = self._backend_method("infer_from_points")(img, points)
        return self._result(mask, score, self._formats(output_formats), _elapsed_ms(start))

    def segment_batch(
        self,
        image: ImageInput,
        boxes: list[Box] | None = None,
        points: list[list[Point]] | None = None,
        *,
        output_formats: list[str] | None = None,
    ) -> list[SegmentationResult]:
        """One result per box and per point set; the image is encoded once per prompt kind.

        Example:
            >>> results = seg.segment_batch(image, boxes=[(100, 100, 300, 300), (400, 200, 600, 500)])
        """
        start = time.time()
        img = load_image(image)
        formats = self._formats(output_formats)
        results: list[SegmentationResult] = []
        if boxes:
            for box in boxes:
                self._validate_box(box, img.shape)
            masks, scores = self._backend_method("infer_from_boxes_batch")(img, boxes)
            results.extend(self._results(masks, scores, formats, start))
        if points:
            points_start = time.time()
            for point_set in points:
                self._validate_points(point_set, img.shape)
            masks, scores = self._backend_method("infer_from_points_batch")(img, points)
            results.extend(self._results(masks, scores, formats, points_start))
        return results

    def segment(
        self,
        image: ImageInput,
        boxes: list[Box] | None = None,
        points: list[Point] | None = None,
        text: str | None = None,
        exemplar_box: Box | None = None,
        *,
        strategy: Literal["merge", "largest", "all"] = "largest",
        output_formats: list[str] | None = None,
    ) -> list[SegmentationResult]:
        """Several prompts on one image, combined per ``strategy``.

        ``boxes`` give one object each, ``points`` are a single point set for one object,
        ``text`` and ``exemplar_box`` (SAM3) give every matching instance. ``largest`` keeps
        the biggest mask, ``merge`` unions them (needs ``numpy`` in ``output_formats``) and
        ``all`` returns everything.
        """
        if not any([boxes, points, text, exemplar_box]):
            raise InvalidPromptError("Must provide at least one of boxes, points, text or exemplar_box")

        img = load_image(image)  # decode/fetch once for all prompt types
        results: list[SegmentationResult] = []
        if boxes or points:
            results.extend(
                self.segment_batch(
                    img, boxes=boxes, points=[points] if points else None, output_formats=output_formats
                )
            )
        if text:
            results.extend(self.segment_from_text(img, text, output_formats=output_formats))
        if exemplar_box:
            results.extend(self.segment_from_exemplar_box(img, exemplar_box, output_formats=output_formats))

        if strategy == "largest" and len(results) > 1:
            return [max(results, key=lambda r: r.area)]
        if strategy == "merge" and len(results) > 1:
            if any(r.mask is None for r in results):
                raise BackendError("Cannot merge: numpy format required. Add 'numpy' to output_formats")
            merged = np.logical_or.reduce([r.mask for r in results]).astype(np.uint8)
            return [
                self._result(
                    merged,
                    float(np.mean([r.score for r in results])),
                    output_formats or self.config.outputs.default_formats,
                    sum(r.latency_ms for r in results),
                    postprocess=False,
                )
            ]
        return results

    def segment_auto(
        self,
        image: ImageInput,
        *,
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.88,
        stability_score_thresh: float = 0.95,
        output_formats: list[str] | None = None,
    ) -> list[SegmentationResult]:
        """Every object in the image, no prompts (SAM v1/v2 automatic mask generator).

        Args:
            points_per_side: Grid density of the sampled point prompts.
            pred_iou_thresh: Minimum predicted IoU for a mask to be kept.
            stability_score_thresh: Minimum stability score for a mask to be kept.
        """
        start = time.time()
        img = load_image(image)
        raw_masks = self._backend_method("generate_all")(
            img,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
        )
        masks = [m["segmentation"].astype(np.uint8) for m in raw_masks]
        scores = [float(m.get("predicted_iou", m.get("stability_score", 0.9))) for m in raw_masks]
        return self._results(masks, scores, self._formats(output_formats), start)

    # --- Concept prompts (SAM3): every matching instance ---

    def segment_from_text(
        self, image: ImageInput, text: str, *, output_formats: list[str] | None = None
    ) -> list[SegmentationResult]:
        """Every instance of the concept described by ``text``."""
        start = time.time()
        img = load_image(image)
        masks, scores = self._backend_method("infer_from_text")(img, text)
        return self._results(masks, scores, output_formats or self.config.outputs.default_formats, start)

    def segment_from_exemplar_box(
        self, image: ImageInput, box: Box, *, output_formats: list[str] | None = None
    ) -> list[SegmentationResult]:
        """Every object visually similar to the one inside ``box``."""
        start = time.time()
        img = load_image(image)
        self._validate_box(box, img.shape)
        masks, scores = self._backend_method("infer_from_exemplar_box")(img, box)
        return self._results(masks, scores, output_formats or self.config.outputs.default_formats, start)

    def segment_from_text_and_box(
        self, image: ImageInput, text: str, box: Box, *, output_formats: list[str] | None = None
    ) -> list[SegmentationResult]:
        """Text prompt refined by a positive exemplar box."""
        start = time.time()
        img = load_image(image)
        self._validate_box(box, img.shape)
        masks, scores = self._backend_method("infer_from_text_and_box")(img, text, box)
        return self._results(masks, scores, output_formats or self.config.outputs.default_formats, start)

    def segment_from_text_batch(
        self,
        image: ImageInput,
        text_prompts: list[str],
        *,
        output_formats: list[str] | None = None,
        min_score: float = 0.0,
    ) -> dict[str, list[SegmentationResult]]:
        """Several concepts in one image with a shared encoding; results keyed by prompt.

        Example:
            >>> results = seg.segment_from_text_batch(img, ["apple", "leaf", "stem"], min_score=0.5)
            >>> print(f"Found {len(results['apple'])} apples")
        """
        start = time.time()
        img = load_image(image)
        masks_by_text, scores_by_text = self._backend_method("infer_from_text_batch")(img, text_prompts)
        total_ms = _elapsed_ms(start)
        formats = output_formats or self.config.outputs.default_formats

        results: dict[str, list[SegmentationResult]] = {}
        for text in text_prompts:
            pairs = list(zip(masks_by_text.get(text, []), scores_by_text.get(text, [])))
            per_prompt_ms = total_ms / len(text_prompts)
            per_item_ms = per_prompt_ms / len(pairs) if pairs else per_prompt_ms
            results[text] = [
                self._result(mask, score, formats, per_item_ms) for mask, score in pairs if score >= min_score
            ]
        return results

    def segment_from_text_batch_merged(
        self,
        image: ImageInput,
        text_prompts: list[str],
        *,
        output_formats: list[str] | None = None,
        min_score: float = 0.0,
        iou_threshold: float = 0.8,
    ) -> list[SegmentationResult]:
        """``segment_from_text_batch`` flattened and de-duplicated across prompts.

        Results are labelled with their prompt (``text_label``) and visited best score first;
        one that overlaps an already kept mask by more than ``iou_threshold`` is dropped.
        Masks are compared as numpy arrays, so ``output_formats`` must include ``numpy``
        (the default here) for the de-duplication to apply.
        """
        by_text = self.segment_from_text_batch(
            image, text_prompts, output_formats=output_formats or ["numpy"], min_score=min_score
        )
        candidates = []
        for text, results in by_text.items():
            for result in results:
                result.text_label = text
                candidates.append(result)
        candidates.sort(key=lambda r: r.score, reverse=True)

        kept: list[SegmentationResult] = []
        for result in candidates:
            duplicate = any(
                result.mask is not None
                and other.mask is not None
                and compute_iou(result.mask, other.mask) > iou_threshold
                for other in kept
            )
            if not duplicate:
                kept.append(result)
        return kept

    # --- Helpers ---

    def _backend_method(self, name: str) -> Any:
        """A backend capability, or ``UnsupportedOperationError`` if the loaded model lacks it.

        Backends may omit a method or define it as a stub raising NotImplementedError.
        """
        if self.backend is None:
            raise BackendError("Backend not loaded")
        unsupported = UnsupportedOperationError(
            f"'{self.config.runtime.backend}_{self.config.model.name}' does not support {name}; "
            "text/exemplar prompts require sam_v3, auto-segmentation requires sam_v1/sam_v2"
        )
        method = getattr(self.backend, name, None)
        if method is None:
            raise unsupported

        def call(*args: Any, **kwargs: Any) -> Any:
            try:
                return method(*args, **kwargs)
            except NotImplementedError as e:
                raise unsupported from e

        return call

    @staticmethod
    def _validate_box(box: Box, image_shape: tuple[int, ...]) -> None:
        x1, y1, x2, y2 = box
        h, w = image_shape[:2]
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            raise InvalidPromptError(f"Box {box} out of image bounds ({w}x{h})")
        if x2 <= x1 or y2 <= y1:
            raise InvalidPromptError(f"Invalid box dimensions: {box}")

    @staticmethod
    def _validate_points(points: list[Point], image_shape: tuple[int, ...]) -> None:
        h, w = image_shape[:2]
        for x, y, label in points:
            if x < 0 or y < 0 or x >= w or y >= h:
                raise InvalidPromptError(f"Point ({x}, {y}) out of image bounds ({w}x{h})")
            if label not in (0, 1):
                raise InvalidPromptError(f"Point label must be 0 or 1, got {label}")

    def _formats(self, output_formats: list[str] | None) -> list[str]:
        return self.config.outputs.default_formats if output_formats is None else output_formats  # type: ignore[return-value]

    def _results(
        self, masks: list[np.ndarray], scores: list[float], formats: list[str], start: float
    ) -> list[SegmentationResult]:
        """One result per mask; the time since ``start`` is split evenly across them."""
        total_ms = _elapsed_ms(start)
        per_item_ms = total_ms / len(masks) if masks else total_ms
        return [self._result(mask, score, formats, per_item_ms) for mask, score in zip(masks, scores)]

    def _result(
        self,
        mask: np.ndarray,
        score: float,
        formats: list[str],
        latency_ms: float,
        *,
        postprocess: bool = True,
    ) -> SegmentationResult:
        if postprocess:
            mask = self._postprocess_mask(mask)
        result = SegmentationResult(
            score=score,
            area=int(np.sum(mask)),
            latency_ms=latency_ms,
            model_info={
                "name": self.config.model.name,
                "backend": self.config.runtime.backend,
                "device": self.config.runtime.device,
            },
            request_id=str(uuid.uuid4()),
        )
        if np.any(mask):
            coords = np.argwhere(mask)
            y1, x1 = coords.min(axis=0)
            y2, x2 = coords.max(axis=0)
            result.bbox = (int(x1), int(y1), int(x2), int(y2))

        for fmt in formats:
            if fmt == "numpy":
                result.mask = mask
            elif fmt == "rle":
                result.rle = mask_to_rle(mask)
            elif fmt == "polygons":
                result.polygons = mask_to_polygons(
                    mask,
                    tolerance=self.config.outputs.simplify_tolerance,
                    smooth_tolerance=self.config.outputs.smooth_tolerance,
                )
            elif fmt == "png":
                result.png_bytes = mask_to_png_bytes(mask)
        return result

    def _postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        if self.config.postprocess.remove_small_components:
            mask = remove_small_components(mask, min_area=int(self.config.outputs.min_area_ratio * mask.size))
        if self.config.postprocess.morphological_closing:
            mask = apply_morphology(
                mask, operation="closing", kernel_size=self.config.postprocess.closing_kernel_size
            )
        return mask


def _elapsed_ms(start: float) -> float:
    return (time.time() - start) * 1000
