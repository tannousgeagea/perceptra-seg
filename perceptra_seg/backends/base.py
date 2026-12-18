"""The surface every SAM backend implements.

Masks are HxW uint8 (0/1), boxes are pixel (x1, y1, x2, y2), points are (x, y, label) with
label 1 = positive, 0 = negative. A backend marks a capability it lacks by raising
``NotImplementedError`` or by leaving the method out (``generate_all`` on SAM3,
``infer_from_text_batch`` on SAM v1/v2); the Segmentor turns both into
``UnsupportedOperationError``.
"""

from typing import Any, Protocol, runtime_checkable

import numpy as np

from perceptra_seg.config import SegmentorConfig

Box = tuple[int, int, int, int]
Point = tuple[int, int, int]


@runtime_checkable
class BaseSAMBackend(Protocol):
    def __init__(self, config: SegmentorConfig) -> None: ...

    def load(self) -> None:
        """Load the weights; raises ``ModelLoadError``."""
        ...

    def close(self) -> None: ...

    # Geometric prompts: one object per prompt.
    def infer_from_box(self, image: np.ndarray, box: Box) -> tuple[np.ndarray, float]: ...

    def infer_from_points(self, image: np.ndarray, points: list[Point]) -> tuple[np.ndarray, float]: ...

    def infer_from_boxes_batch(
        self, image: np.ndarray, boxes: list[Box]
    ) -> tuple[list[np.ndarray], list[float]]: ...

    def infer_from_points_batch(
        self, image: np.ndarray, points_list: list[list[Point]]
    ) -> tuple[list[np.ndarray], list[float]]: ...

    # Concept prompts (SAM3): every matching instance in the image.
    def infer_from_text(self, image: np.ndarray, text: str) -> tuple[list[np.ndarray], list[float]]: ...

    def infer_from_text_batch(
        self, image: np.ndarray, text_prompts: list[str]
    ) -> tuple[dict[str, list[np.ndarray]], dict[str, list[float]]]:
        """Several text prompts against one shared image encoding, keyed by prompt."""
        ...

    def infer_from_exemplar_box(
        self, image: np.ndarray, box: Box
    ) -> tuple[list[np.ndarray], list[float]]:
        """Every object that looks like the one inside ``box``."""
        ...

    def infer_from_text_and_box(
        self, image: np.ndarray, text: str, box: Box
    ) -> tuple[list[np.ndarray], list[float]]:
        """Text prompt refined by a positive exemplar box."""
        ...

    # Automatic mask generation (SAM v1/v2): dicts with "segmentation" and "predicted_iou".
    def generate_all(
        self,
        image: np.ndarray,
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.88,
        stability_score_thresh: float = 0.95,
    ) -> list[dict[str, Any]]: ...
